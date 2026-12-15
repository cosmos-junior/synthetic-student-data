"""API, auth, workspace, upload, profiling, and workflow tests for the datasets backend."""

from pathlib import Path
from datetime import timedelta
from unittest.mock import patch
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.utils import timezone
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APIClient, APITestCase
from rest_framework.authtoken.models import Token

from .models import EvaluationResult, GenerationJob, InstitutionalDataset, MLUtilityEvaluation, Workspace


class DatasetAPITests(APITestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(
            username="researcher", email="researcher@example.com", password="secure-password-123"
        )
        self.other_user = User.objects.create_user(
            username="other", email="other@example.com", password="secure-password-456"
        )

    def set_csrf_header(self):
        response = self.client.get(reverse("auth-csrf"))
        self.client.credentials(HTTP_X_CSRFTOKEN=response.data["csrf_token"])

    def test_health_check_is_public(self):
        response = self.client.get(reverse("health-check"))
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["status"], "ok")

    def test_register_login_by_email_change_password_and_logout(self):
        self.set_csrf_header()
        reg_resp = self.client.post(
            reverse("auth-register"),
            {
                "full_name": "Jane Doe",
                "username": "new_user",
                "email": "new@example.com",
                "password": "strongpassword99",
                "confirm_password": "strongpassword99",
                "terms_accepted": True,
            },
            format="json",
        )
        self.assertEqual(reg_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(reg_resp.data["user"]["full_name"], "Jane Doe")
        self.assertNotIn("token", reg_resp.data)
        self.assertTrue(self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME]["httponly"])

        # Duplicate email rejected
        dup_resp = self.client.post(
            reverse("auth-register"),
            {
                "username": "another_user",
                "email": "new@example.com",
                "password": "strongpassword99",
                "confirm_password": "strongpassword99",
                "terms_accepted": True,
            },
            format="json",
        )
        self.assertEqual(dup_resp.status_code, status.HTTP_400_BAD_REQUEST)

        # Login using email
        login_resp = self.client.post(
            reverse("auth-login"),
            {"identifier": "new@example.com", "password": "strongpassword99", "remember_me": False},
            format="json",
        )
        self.assertEqual(login_resp.status_code, status.HTTP_200_OK)
        self.assertNotIn("token", login_resp.data)
        self.assertEqual(self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME]["max-age"], "")

        status_resp = self.client.get(reverse("auth-status"))
        self.assertTrue(status_resp.data["authenticated"])
        old_cookie = self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME].value

        # Change password rotates token
        cp_resp = self.client.post(
            reverse("auth-change-password"),
            {
                "current_password": "strongpassword99",
                "new_password": "evenstrongerpassword123",
                "confirm_password": "evenstrongerpassword123",
                "remember_me": False,
            },
            format="json",
        )
        self.assertEqual(cp_resp.status_code, status.HTTP_200_OK)
        self.assertNotIn("token", cp_resp.data)
        self.assertNotEqual(old_cookie, self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME].value)

        logout_resp = self.client.post(reverse("auth-logout"))
        self.assertEqual(logout_resp.status_code, status.HTTP_200_OK)
        self.assertFalse(self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME].value)

    def test_jobs_require_authentication(self):
        response = self.client.get(reverse("generation-job-list"))
        self.assertIn(response.status_code, (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

    def test_expired_token_is_rejected(self):
        token = Token.objects.create(user=self.user)
        Token.objects.filter(pk=token.pk).update(
            created=timezone.now() - timedelta(seconds=settings.API_TOKEN_TTL_SECONDS + 1)
        )
        self.client.cookies[settings.AUTH_TOKEN_COOKIE_NAME] = token.key
        cookie_response = self.client.get(reverse("generation-job-list"))
        self.assertEqual(cookie_response.status_code, status.HTTP_401_UNAUTHORIZED)

        self.client.cookies.pop(settings.AUTH_TOKEN_COOKIE_NAME)
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token.key}")

        response = self.client.get(reverse("generation-job-list"))

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_refresh_rotates_token_and_logout_revokes_it(self):
        token = Token.objects.create(user=self.user)
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token.key}")

        refresh_response = self.client.post(reverse("auth-refresh"), {}, format="json")

        self.assertEqual(refresh_response.status_code, status.HTTP_200_OK)
        self.assertIn("token", refresh_response.data)
        new_token = refresh_response.data["token"]
        self.assertNotEqual(token.key, new_token)
        self.assertIn("expires_at", refresh_response.data)
        self.assertFalse(Token.objects.filter(key=token.key).exists())

        self.client.credentials()
        self.set_csrf_header()
        logout_response = self.client.post(reverse("auth-logout"))
        self.assertEqual(logout_response.status_code, status.HTTP_200_OK)
        self.assertFalse(Token.objects.filter(key=new_token).exists())

    def test_existing_bearer_token_clients_remain_supported(self):
        self.set_csrf_header()
        login_response = self.client.post(
            reverse("api-token-auth"),
            {"identifier": self.user.username, "password": "secure-password-123"},
            format="json",
        )
        self.assertEqual(login_response.status_code, status.HTTP_200_OK)
        token = login_response.data["token"]
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token}")

        profile_response = self.client.get(reverse("auth-profile"))
        logout_response = self.client.post(reverse("auth-logout"))

        self.assertEqual(profile_response.status_code, status.HTTP_200_OK)
        self.assertEqual(profile_response.data["username"], self.user.username)
        self.assertEqual(logout_response.status_code, status.HTTP_200_OK)
        self.assertFalse(Token.objects.filter(key=token).exists())

    def test_login_failures_do_not_disclose_account_state(self):
        self.set_csrf_header()
        self.user.is_active = False
        self.user.save(update_fields=["is_active"])

        missing_user = self.client.post(
            reverse("auth-login"),
            {"identifier": "missing@example.com", "password": "valid-password"},
            format="json",
        )
        inactive_user = self.client.post(
            reverse("auth-login"),
            {"identifier": self.user.username, "password": "secure-password-123"},
            format="json",
        )

        self.assertEqual(missing_user.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(inactive_user.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(missing_user.data, inactive_user.data)

    def test_registration_rejects_passwords_shorter_than_twelve_characters(self):
        self.set_csrf_header()
        response = self.client.post(
            reverse("auth-register"),
            {
                "username": "short_password_user",
                "email": "short@example.com",
                "password": "short-pass1",
                "confirm_password": "short-pass1",
                "terms_accepted": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("password", response.data)

    def test_cookie_authentication_requires_csrf_for_unsafe_requests(self):
        client = APIClient(enforce_csrf_checks=True)
        login_response = client.post(
            reverse("auth-login"),
            {"identifier": self.user.username, "password": "secure-password-123"},
            format="json",
        )
        self.assertEqual(login_response.status_code, status.HTTP_403_FORBIDDEN)

        csrf_response = client.get(reverse("auth-csrf"))
        csrf_token = csrf_response.data["csrf_token"]
        login_response = client.post(
            reverse("auth-login"),
            {"identifier": self.user.username, "password": "secure-password-123"},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        self.assertEqual(login_response.status_code, status.HTTP_200_OK)

        logout_response = client.post(reverse("auth-logout"))
        self.assertEqual(logout_response.status_code, status.HTTP_403_FORBIDDEN)
        logout_response = client.post(
            reverse("auth-logout"),
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        self.assertEqual(logout_response.status_code, status.HTTP_200_OK)

    def test_workspace_and_quoted_csv_upload_profile_preview_metadata_and_ownership(self):
        self.client.force_authenticate(user=self.user)
        ws_resp = self.client.post(
            reverse("workspace-list"),
            {"name": "Cohort 2026", "description": "Student records study"},
            format="json",
        )
        self.assertEqual(ws_resp.status_code, status.HTTP_201_CREATED)
        ws_id = ws_resp.data["id"]

        csv_content = (
            b'"student_id","age, years",gender,programme,year_of_study,attendance_percentage,coursework_score,exam_score,final_score,grade,academic_status\n'
            b'IN700001,20,Male,BIT,2,85,70,80,76.0,A,Pass\n'
            b'IN700002,22,Female,BCS,3,65,30,35,33.0,E,Fail\n'
        )
        upload = SimpleUploadedFile("sample.csv", csv_content, content_type="text/csv")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "Sample Student Data",
                "category": "student_academic",
                "authorization_confirmed": "true",
                "workspace": ws_id,
            },
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        dataset_id = resp.data["id"]
        self.assertEqual(resp.data["row_count"], 2)
        self.assertIn("student_id", resp.data["profile_json"]["identifier_candidates"])

        # Preview paginated
        prev_resp = self.client.get(
            reverse("institutional-dataset-preview", args=[dataset_id]), {"page": 1, "page_size": 1}
        )
        self.assertEqual(prev_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(prev_resp.data["rows"]), 1)

        # Confirm metadata & preprocessing
        confirm_resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[dataset_id]),
            {
                "column_overrides": {"student_id": "id", "year_of_study": "ordinal"},
                "preprocessing_config": {"missing_strategy": "impute_median_mode", "excluded_columns": []},
            },
            format="json",
        )
        self.assertEqual(confirm_resp.status_code, status.HTTP_200_OK)
        self.assertTrue(confirm_resp.data["metadata_confirmed"])
        self.assertEqual(confirm_resp.data["metadata_version"], 2)

        # Ownership isolation: other_user cannot access this dataset or workspace
        self.client.force_authenticate(user=self.other_user)
        self.assertEqual(
            self.client.get(reverse("institutional-dataset-detail", args=[dataset_id])).status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(
            self.client.get(reverse("workspace-detail", args=[ws_id])).status_code,
            status.HTTP_404_NOT_FOUND,
        )

        # Clean up uploaded file via owner DELETE
        self.client.force_authenticate(user=self.user)
        self.assertEqual(
            self.client.delete(reverse("institutional-dataset-detail", args=[dataset_id])).status_code,
            status.HTTP_204_NO_CONTENT,
        )

    def test_create_gaussian_copula_job_preview_download_pdf_and_ownership(self):
        self.client.force_authenticate(user=self.user)
        response = self.client.post(
            reverse("generation-job-list"),
            {"model_type": "gaussian_copula", "num_rows": 25, "random_seed": 7},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["status"], "completed")
        self.assertTrue(response.data["validation_passed"])
        self.assertIn("fidelity", response.data["evaluation_json"])
        self.assertIn("privacy", response.data["evaluation_json"])
        self.assertIn("suitability_assessment", response.data["evaluation_json"])

        job_id = response.data["id"]

        # Ownership isolation: other_user cannot view or download this job
        self.client.force_authenticate(user=self.other_user)
        self.assertEqual(
            self.client.get(reverse("generation-job-detail", args=[job_id])).status_code,
            status.HTTP_404_NOT_FOUND,
        )

        self.client.force_authenticate(user=self.user)
        preview_resp = self.client.get(reverse("generation-job-preview", args=[job_id]), {"limit": 5})
        self.assertEqual(preview_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(preview_resp.data["rows"]), 5)
        self.assertTrue(str(preview_resp.data["rows"][0]["student_id"]).startswith("IN7"))

        download_resp = self.client.get(reverse("generation-job-download", args=[job_id]))
        self.assertEqual(download_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(download_resp["Content-Type"], "text/csv")
        download_resp.close()

        pdf_resp = self.client.get(reverse("generation-job-report-pdf", args=[job_id]))
        self.assertEqual(pdf_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(pdf_resp["Content-Type"], "application/pdf")

        # Clean up test-generated job CSV
        job = GenerationJob.objects.get(id=job_id)
        output_path = Path(settings.PROJECT_ROOT) / job.output_file
        if output_path.exists():
            output_path.unlink()

    def test_ctgan_batch_size_validation(self):
        self.client.force_authenticate(user=self.user)
        response = self.client.post(
            reverse("generation-job-list"),
            {"model_type": "ctgan", "num_rows": 50, "batch_size": 35},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("batch_size", response.data)

    def test_evaluation_list_returns_saved_results(self):
        EvaluationResult.objects.create(
            model_name="Gaussian Copula",
            quality_overall=0.9354,
            column_shapes=0.9548,
            column_pair_trends=0.9161,
            data_validity=1.0,
            data_structure=1.0,
            new_row_synthesis=1.0,
            dcr_baseline_protection=0.1916,
            disclosure_protection=0.8648,
            privacy_risk_label="Moderate observed risk",
            status_accuracy=0.85,
            status_macro_f1=0.6789,
            final_score_r2=0.5824,
            final_score_rmse=8.6615,
        )
        self.client.force_authenticate(user=self.user)
        response = self.client.get(reverse("evaluation-list"))
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(response.data), 1)
        self.assertEqual(response.data[0]["model_name"], "Gaussian Copula")

    def test_batch_generation_generic_dataset_no_ids_preview_and_download(self):
        self.client.force_authenticate(user=self.user)
        csv_content = (
            b"gender,math score,reading score,writing score\n"
            b"female,72,72,74\n"
            b"male,69,90,88\n"
            b"female,90,95,93\n"
            b"male,47,57,44\n"
            b"female,76,78,75\n"
            b"male,71,83,78\n"
            b"female,88,95,92\n"
            b"male,40,43,39\n"
            b"male,64,64,67\n"
            b"female,38,60,50\n"
            b"male,58,54,52\n"
            b"female,65,81,73\n"
        )
        upload = SimpleUploadedFile("generic_scores.csv", csv_content, content_type="text/csv")
        ds_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "Generic Scores",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_resp.status_code, status.HTTP_201_CREATED)
        dataset_id = ds_resp.data["id"]

        # Exclude gender, leaving only 3 numeric columns and zero identifier columns
        self.assertEqual(
            self.client.post(
                reverse("institutional-dataset-confirm-metadata", args=[dataset_id]),
                {
                    "column_overrides": {
                        "gender": "categorical",
                        "math score": "numerical",
                        "reading score": "numerical",
                        "writing score": "numerical",
                    },
                    "preprocessing_config": {
                        "missing_strategy": "keep",
                        "excluded_columns": ["gender"],
                    },
                },
                format="json",
            ).status_code,
            status.HTTP_200_OK,
        )

        batch_resp = self.client.post(
            reverse("generation-job-batch"),
            {
                "dataset": dataset_id,
                "model_types": ["gaussian_copula", "tvae"],
                "num_rows": 15,
                "epochs": 5,
                "batch_size": 10,
            },
            format="json",
        )
        self.assertEqual(batch_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(batch_resp.data), 2)

        for job_data in batch_resp.data:
            job_id = job_data["id"]
            self.assertEqual(job_data["status"], "completed")
            self.assertIn(job_id, job_data["output_file"])

            prev_resp = self.client.get(reverse("generation-job-preview", args=[job_id]), {"limit": 5})
            self.assertEqual(prev_resp.status_code, status.HTTP_200_OK)
            self.assertNotIn("student_id", prev_resp.data["columns"])
            self.assertEqual(prev_resp.data["columns"], ["math score", "reading score", "writing score"])

            dl_resp = self.client.get(reverse("generation-job-download", args=[job_id]))
            self.assertEqual(dl_resp.status_code, status.HTTP_200_OK)
            dl_resp.close()

            job_obj = GenerationJob.objects.get(id=job_id)
            out_path = Path(settings.PROJECT_ROOT) / job_obj.output_file
            if out_path.exists():
                out_path.unlink()

        self.client.delete(reverse("institutional-dataset-detail", args=[dataset_id]))

    def test_evaluation_error_does_not_mark_generated_job_failed(self):
        self.client.force_authenticate(user=self.user)
        with patch("datasets.services.evaluate_statistical_fidelity", side_effect=RuntimeError("Eval boom")):
            resp = self.client.post(
                reverse("generation-job-list"),
                {"model_type": "gaussian_copula", "num_rows": 20},
                format="json",
            )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(resp.data["status"], "completed")
        self.assertEqual(resp.data["evaluation_json"]["evaluation_error"], "Eval boom")

        job_id = resp.data["id"]
        prev_resp = self.client.get(reverse("generation-job-preview", args=[job_id]))
        self.assertEqual(prev_resp.status_code, status.HTTP_200_OK)

        dl_resp = self.client.get(reverse("generation-job-download", args=[job_id]))
        self.assertEqual(dl_resp.status_code, status.HTTP_200_OK)
        dl_resp.close()

        job_obj = GenerationJob.objects.get(id=job_id)
        out_path = Path(settings.PROJECT_ROOT) / job_obj.output_file
        if out_path.exists():
            out_path.unlink()

    def test_ml_utility_targets_run_compare_all_three_models_and_failure_handling(self):
        self.client.force_authenticate(user=self.user)
        lines = ["gender,race/ethnicity,parental level of education,lunch,test preparation course,math score,reading score,writing score"]
        for i in range(40):
            prep = "completed" if i % 2 == 0 else "none"
            gender = "female" if i % 3 == 0 else "male"
            lunch = "standard" if i % 4 != 0 else "free/reduced"
            math = 55 + (i % 35) + (5 if prep == "completed" else 0)
            lines.append(f"{gender},group A,bachelor's degree,{lunch},{prep},{math},{math+2},{math+1}")
        upload = SimpleUploadedFile("StudentsPerformance.csv", "\n".join(lines).encode("utf-8"), content_type="text/csv")

        ds_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "StudentsPerformance",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_resp.status_code, status.HTTP_201_CREATED)
        dataset_id = ds_resp.data["id"]

        targets_resp = self.client.get(reverse("ml-utility-targets"), {"dataset": dataset_id})
        self.assertEqual(targets_resp.status_code, status.HTTP_200_OK)
        rec_map = {t["column"]: t["task_type"] for t in targets_resp.data["targets"]}
        self.assertEqual(rec_map["math score"], "regression")
        self.assertEqual(rec_map["test preparation course"], "classification")

        batch_resp = self.client.post(
            reverse("generation-job-batch"),
            {
                "dataset": dataset_id,
                "model_types": ["gaussian_copula", "ctgan", "tvae"],
                "num_rows": 40,
                "epochs": 5,
                "batch_size": 10,
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(batch_resp.status_code, status.HTTP_201_CREATED)
        job_ids = [j["id"] for j in batch_resp.data]

        # 1. Regression on math score across all 3 models
        reg_resp = self.client.post(
            reverse("ml-utility-run"),
            {
                "job_ids": job_ids,
                "target_column": "math score",
                "task_type": "regression",
                "algorithm": "random_forest",
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(reg_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(reg_resp.data), 3)
        trtr_r2_values = {r["trtr_metrics"]["r2"] for r in reg_resp.data}
        self.assertEqual(len(trtr_r2_values), 1)  # identical real test split
        for r in reg_resp.data:
            self.assertEqual(r["status"], "completed")
            self.assertIn("r2", r["tstr_metrics"])
            self.assertIn("rmse", r["tstr_metrics"])
            self.assertIn("mae", r["tstr_metrics"])

        # 2. Classification on test preparation course
        clf_resp = self.client.post(
            reverse("ml-utility-run"),
            {
                "job_ids": [job_ids[0]],
                "target_column": "test preparation course",
                "task_type": "classification",
                "algorithm": "logistic_regression",
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(clf_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(clf_resp.data[0]["status"], "completed")
        self.assertIn("macro_f1", clf_resp.data[0]["tstr_metrics"])

        # 3. Missing target column -> failed evaluation with error_message
        fail_resp = self.client.post(
            reverse("ml-utility-run"),
            {
                "job_ids": [job_ids[0]],
                "target_column": "nonexistent_col",
                "task_type": "regression",
                "algorithm": "random_forest",
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(fail_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(fail_resp.data[0]["status"], "failed")
        self.assertIn("nonexistent_col", fail_resp.data[0]["error_message"])

        # 4. Ownership isolation
        self.client.force_authenticate(user=self.other_user)
        other_list = self.client.get(reverse("ml-utility-list"))
        self.assertEqual(other_list.status_code, status.HTTP_200_OK)
        self.assertEqual(len(other_list.data), 0)

        self.client.force_authenticate(user=self.user)
        for jid in job_ids:
            j = GenerationJob.objects.get(id=jid)
            p = Path(settings.PROJECT_ROOT) / j.output_file
            if p.exists():
                p.unlink()
        self.client.delete(reverse("institutional-dataset-detail", args=[dataset_id]))

    def test_ml_utility_rejects_mismatched_version_or_preprocessing_and_tracks_multi_seed_experiment_group(self):
        self.client.force_authenticate(user=self.user)
        lines = ["group_label,feature_x,target_score"]
        for i in range(60):
            lbl = "alpha" if i % 2 == 0 else "beta"
            x = 10 + i
            y = 2 * x + (5 if lbl == "alpha" else 0)
            lines.append(f"{lbl},{x},{y}")
        upload = SimpleUploadedFile("ExperimentControl.csv", "\n".join(lines).encode("utf-8"), content_type="text/csv")

        ds_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "ExperimentControl",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_resp.status_code, status.HTTP_201_CREATED)
        dataset_id = ds_resp.data["id"]

        job1_resp = self.client.post(
            reverse("generation-job-list"),
            {
                "dataset": dataset_id,
                "model_type": "gaussian_copula",
                "num_rows": 30,
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(job1_resp.status_code, status.HTTP_201_CREATED)
        job1_id = job1_resp.data["id"]

        # Confirm metadata + change preprocessing strategy -> increments metadata_version
        meta_resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[dataset_id]),
            {
                "column_overrides": {
                    "group_label": "categorical",
                    "feature_x": "numerical",
                    "target_score": "numerical",
                },
                "preprocessing_config": {
                    "missing_strategy": "impute_median_mode",
                    "excluded_columns": [],
                },
            },
            format="json",
        )
        self.assertEqual(meta_resp.status_code, status.HTTP_200_OK)

        batch_resp = self.client.post(
            reverse("generation-job-batch"),
            {
                "dataset": dataset_id,
                "model_types": ["gaussian_copula", "tvae"],
                "num_rows": 40,
                "epochs": 5,
                "batch_size": 10,
                "random_seed": 7,
            },
            format="json",
        )
        self.assertEqual(batch_resp.status_code, status.HTTP_201_CREATED)
        compatible_ids = [j["id"] for j in batch_resp.data]

        # Mixing job1 (metadata_version=1, missing_strategy=keep) with job2 (version=2, impute_median_mode) must fail
        mismatch_resp = self.client.post(
            reverse("ml-utility-run"),
            {
                "job_ids": [job1_id, compatible_ids[0]],
                "target_column": "target_score",
                "task_type": "regression",
                "algorithm": "random_forest",
                "seeds": [42, 7],
            },
            format="json",
        )
        self.assertEqual(mismatch_resp.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("dataset version", mismatch_resp.data["detail"].lower())

        # Compatible jobs run cleanly with repeated seeds under a shared experiment_group
        ok_resp = self.client.post(
            reverse("ml-utility-run"),
            {
                "job_ids": compatible_ids,
                "target_column": "target_score",
                "task_type": "regression",
                "algorithm": "random_forest",
                "seeds": [42, 7],
            },
            format="json",
        )
        self.assertEqual(ok_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(ok_resp.data), 2)
        group_ids = {r["experiment_group"] for r in ok_resp.data}
        self.assertEqual(len(group_ids), 1)
        group_id = next(iter(group_ids))
        for r in ok_resp.data:
            self.assertEqual(r["status"], "completed")
            self.assertEqual(r["seeds"], [42, 7])
            self.assertEqual(r["successful_repetitions"], 2)
            self.assertIn("r2_std", r["trtr_metrics"])
            self.assertIn("r2_std", r["tstr_metrics"])
        # Same real splits for every synthesizer
        self.assertEqual(ok_resp.data[0]["trtr_metrics"]["r2"], ok_resp.data[1]["trtr_metrics"]["r2"])
        self.assertEqual(ok_resp.data[0]["trtr_metrics"]["r2_std"], ok_resp.data[1]["trtr_metrics"]["r2_std"])

        filtered_resp = self.client.get(reverse("ml-utility-list"), {"experiment_group": group_id})
        self.assertEqual(filtered_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(filtered_resp.data), 2)

        for jid in [job1_id, *compatible_ids]:
            j = GenerationJob.objects.get(id=jid)
            p = Path(settings.PROJECT_ROOT) / j.output_file
            if p.exists():
                p.unlink()
        self.client.delete(reverse("institutional-dataset-detail", args=[dataset_id]))

    def test_privacy_evaluation_splits_holdout_before_fitting_privacy_synthesizer(self):
        import pandas as pd
        from sklearn.model_selection import train_test_split
        import datasets.services.generation_service as gen_svc

        self.client.force_authenticate(user=self.user)
        lines = ["segment,feature_a,feature_b"]
        for i in range(70):
            seg = "north" if i % 2 == 0 else "south"
            lines.append(f"{seg},{100.0 + i},{200.0 + i * 2}")
        upload = SimpleUploadedFile("PrivacyIsolation.csv", "\n".join(lines).encode("utf-8"), content_type="text/csv")

        ds_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "PrivacyIsolation",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_resp.status_code, status.HTTP_201_CREATED)
        dataset_id = ds_resp.data["id"]

        fitted_frames: list[pd.DataFrame] = []
        real_builder = gen_svc._build_synthesizer_factory

        def spying_builder(job):
            inner_factory = real_builder(job)

            def make_synth(metadata):
                synth = inner_factory(metadata)
                orig_fit = synth.fit

                def spy_fit(data, *args, **kwargs):
                    if isinstance(data, dict):
                        for tbl in data.values():
                            fitted_frames.append(tbl.copy())
                    return orig_fit(data, *args, **kwargs)

                synth.fit = spy_fit
                return synth

            return make_synth

        with patch.object(gen_svc, "build_synthesizer_factory", side_effect=spying_builder):
            job_resp = self.client.post(
                reverse("generation-job-list"),
                {
                    "dataset": dataset_id,
                    "model_type": "gaussian_copula",
                    "num_rows": 30,
                    "random_seed": 42,
                },
                format="json",
            )

        self.assertEqual(job_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(job_resp.data["status"], "completed")
        self.assertEqual(len(fitted_frames), 2)

        full_fit_df, priv_fit_df = fitted_frames
        self.assertEqual(len(full_fit_df), 70)
        raw_df = pd.read_csv(Path(settings.PROJECT_ROOT) / InstitutionalDataset.objects.get(id=dataset_id).file_path)
        expected_member, expected_holdout = train_test_split(raw_df, test_size=0.3, random_state=42)
        self.assertEqual(len(priv_fit_df), len(expected_member))
        self.assertEqual(set(priv_fit_df["feature_a"]), set(expected_member["feature_a"]))
        self.assertTrue(set(priv_fit_df["feature_a"]).isdisjoint(set(expected_holdout["feature_a"])))

        privacy = job_resp.data["evaluation_json"]["privacy"]
        self.assertEqual(privacy["mia_status"], "completed")
        self.assertGreater(privacy["mia_calibration_size"], 0)
        self.assertGreater(privacy["mia_test_size"], 0)
        self.assertIn("dedicated_member_split_70pct", privacy["reference_populations"]["dcr_and_new_row_synthesis"])
        self.assertEqual(privacy["reference_populations"]["mia"], "disjoint_member_vs_holdout")

        j = GenerationJob.objects.get(id=job_resp.data["id"])
        p = Path(settings.PROJECT_ROOT) / j.output_file
        if p.exists():
            p.unlink()
        self.client.delete(reverse("institutional-dataset-detail", args=[dataset_id]))

    def test_model_evaluation_endpoint_for_uploaded_datetime_dataset_versions_and_isolation(self):
        self.client.force_authenticate(user=self.user)

        # Dataset A with string datetime column + id + numerical/categorical features
        lines_a = ["customer_id,transaction_date,region,amount,quantity"]
        for i in range(40):
            day = (i % 28) + 1
            region = "Nairobi" if i % 2 == 0 else "Mombasa"
            lines_a.append(f"CUST{i:04d},2025-03-{day:02d},{region},{500 + i * 15},{(i % 5) + 1}")
        upload_a = SimpleUploadedFile("RetailTransactions.csv", "\n".join(lines_a).encode("utf-8"), content_type="text/csv")

        ds_a_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload_a,
                "name": "RetailTransactions",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_a_resp.status_code, status.HTTP_201_CREATED)
        ds_a_id = ds_a_resp.data["id"]

        confirm_resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[ds_a_id]),
            {
                "column_overrides": {
                    "customer_id": "id",
                    "transaction_date": "datetime",
                    "region": "categorical",
                    "amount": "numerical",
                    "quantity": "numerical",
                },
                "preprocessing_config": {"missing_strategy": "keep", "excluded_columns": []},
            },
            format="json",
        )
        self.assertEqual(confirm_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(
            confirm_resp.data["metadata_json"]["tables"]["records"]["columns"]["transaction_date"].get("datetime_format"),
            "%Y-%m-%d",
        )

        # Dataset B for multi-dataset isolation testing
        lines_b = ["cat,metric_a,metric_b"] + [f"{'X' if i % 2 == 0 else 'Y'},{10 + i},{20 + i}" for i in range(25)]
        upload_b = SimpleUploadedFile("SecondDataset.csv", "\n".join(lines_b).encode("utf-8"), content_type="text/csv")
        ds_b_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload_b,
                "name": "SecondDataset",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(ds_b_resp.status_code, status.HTTP_201_CREATED)
        ds_b_id = ds_b_resp.data["id"]

        batch_resp = self.client.post(
            reverse("generation-job-batch"),
            {
                "dataset": ds_a_id,
                "model_types": ["gaussian_copula", "ctgan", "tvae"],
                "num_rows": 25,
                "epochs": 3,
                "batch_size": 10,
                "random_seed": 42,
            },
            format="json",
        )
        self.assertEqual(batch_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(batch_resp.data), 3)

        job_b_resp = self.client.post(
            reverse("generation-job-list"),
            {"dataset": ds_b_id, "model_type": "gaussian_copula", "num_rows": 20, "random_seed": 42},
            format="json",
        )
        self.assertEqual(job_b_resp.status_code, status.HTTP_201_CREATED)

        # Verify all 3 jobs for Dataset A evaluated cleanly without datetime_format failure
        eval_a = self.client.get(reverse("evaluation-list"), {"dataset": ds_a_id})
        self.assertEqual(eval_a.status_code, status.HTTP_200_OK)
        self.assertEqual(len(eval_a.data), 3)
        self.assertEqual(
            {item["model_name"] for item in eval_a.data},
            {"Gaussian Copula", "CTGAN", "TVAE"},
        )
        for item in eval_a.data:
            job_obj = GenerationJob.objects.get(id=item["job_id"])
            self.assertEqual(item["dataset"], ds_a_id)
            self.assertEqual(item["dataset_version"], 2)
            self.assertIsNone(item["evaluation_error"])
            self.assertEqual(item["quality_overall"], job_obj.evaluation_json["fidelity"]["quality_overall"])
            self.assertIsNotNone(item["quality_overall"])
            self.assertIsNotNone(item["data_validity"])

        # Does NOT duplicate rows in EvaluationResult table
        self.assertEqual(EvaluationResult.objects.count(), 0)

        # Selecting Dataset B returns only its own experiment
        eval_b = self.client.get(reverse("evaluation-list"), {"dataset": ds_b_id})
        self.assertEqual(eval_b.status_code, status.HTTP_200_OK)
        self.assertEqual(len(eval_b.data), 1)
        self.assertEqual(eval_b.data[0]["dataset"], ds_b_id)

        # Dataset version filtering
        self.assertEqual(len(self.client.get(reverse("evaluation-list"), {"dataset": ds_a_id, "dataset_version": 2}).data), 3)
        self.assertEqual(len(self.client.get(reverse("evaluation-list"), {"dataset": ds_a_id, "dataset_version": 99}).data), 0)

        # Other user cannot view owner's evaluations
        self.client.force_authenticate(user=self.other_user)
        self.assertEqual(len(self.client.get(reverse("evaluation-list"), {"dataset": ds_a_id}).data), 0)
        self.assertEqual(len(self.client.get(reverse("evaluation-list"), {"dataset": "all"}).data), 0)

        # Completed job with missing/errored evaluation_json is NOT excluded and can be re-evaluated
        self.client.force_authenticate(user=self.user)
        first_job = GenerationJob.objects.get(id=eval_a.data[0]["job_id"])
        first_job.evaluation_json = {"evaluation_error": "Prior temporary error"}
        first_job.save(update_fields=["evaluation_json"])

        after_err = self.client.get(reverse("evaluation-list"), {"dataset": ds_a_id})
        self.assertEqual(len(after_err.data), 3)
        err_item = next(x for x in after_err.data if x["job_id"] == str(first_job.id))
        self.assertIsNone(err_item["quality_overall"])
        self.assertEqual(err_item["evaluation_error"], "Prior temporary error")

        reeval = self.client.post(
            reverse("evaluation-run"),
            {"dataset": ds_a_id, "job_ids": [str(first_job.id)]},
            format="json",
        )
        self.assertEqual(reeval.status_code, status.HTTP_200_OK)
        self.assertEqual(len(reeval.data), 1)
        self.assertIsNone(reeval.data[0]["evaluation_error"])
        self.assertIsNotNone(reeval.data[0]["quality_overall"])

        for jid in [j["id"] for j in batch_resp.data] + [job_b_resp.data["id"]]:
            j = GenerationJob.objects.get(id=jid)
            p = Path(settings.PROJECT_ROOT) / j.output_file
            if p.exists():
                p.unlink()
        self.client.delete(reverse("institutional-dataset-detail", args=[ds_a_id]))
        self.client.delete(reverse("institutional-dataset-detail", args=[ds_b_id]))


class DatasetEvaluationSecurityTests(APITestCase):
    """Cross-user access, unsafe uploads, and privacy config enforcement tests."""

    def setUp(self):
        User = get_user_model()
        self.user_a = User.objects.create_user(
            username="user_a", email="a@example.com", password="pass-a-123"
        )
        self.user_b = User.objects.create_user(
            username="user_b", email="b@example.com", password="pass-b-456"
        )

    def _upload_csv(self, user, name="test.csv"):
        self.client.force_authenticate(user=user)
        csv_bytes = b"x,y,z\n1,2,3\n4,5,6\n7,8,9\n10,11,12\n"
        upload = SimpleUploadedFile(name, csv_bytes, content_type="text/csv")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": name, "category": "institutional_generic",
             "authorization_confirmed": "true"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        return resp.data["id"]

    def test_user_b_cannot_read_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.get(reverse("institutional-dataset-detail", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_delete_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.delete(reverse("institutional-dataset-detail", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)
        # Dataset still exists
        self.assertTrue(InstitutionalDataset.objects.filter(id=ds_id).exists())

    def test_user_b_cannot_preview_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.get(reverse("institutional-dataset-preview", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_confirm_metadata_on_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[ds_id]),
            {"column_overrides": {"x": "numerical"}},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_access_user_a_generation_job(self):
        job = GenerationJob.objects.create(
            model_type=GenerationJob.ModelType.GAUSSIAN_COPULA,
            num_rows=20,
            status=GenerationJob.Status.COMPLETED,
            created_by=self.user_a,
        )
        job_id = str(job.id)

        self.client.force_authenticate(user=self.user_b)
        for url_name in [
            "generation-job-detail",
            "generation-job-preview",
            "generation-job-download",
            "generation-job-report-pdf",
        ]:
            resp = self.client.get(reverse(url_name, args=[job_id]))
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND,
                             msg=f"{url_name} should return 404 for user_b")

        # user_b list returns empty
        list_resp = self.client.get(reverse("generation-job-list"))
        self.assertEqual(list_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(list_resp.data), 0)

    def test_user_b_cannot_access_user_a_evaluations(self):
        job = GenerationJob.objects.create(
            model_type=GenerationJob.ModelType.GAUSSIAN_COPULA,
            status=GenerationJob.Status.COMPLETED,
            created_by=self.user_a,
        )
        MLUtilityEvaluation.objects.create(
            generation_job=job,
            model_name="Gaussian Copula",
            target_column="target",
            task_type=MLUtilityEvaluation.TaskType.CLASSIFICATION,
            created_by=self.user_a,
        )
        self.client.force_authenticate(user=self.user_b)

        ml_evaluations = self.client.get(reverse("ml-utility-list"))
        generation_evaluations = self.client.get(reverse("evaluation-list"), {"dataset": "builtin"})

        self.assertEqual(ml_evaluations.status_code, status.HTTP_200_OK)
        self.assertEqual(ml_evaluations.data, [])
        self.assertEqual(generation_evaluations.status_code, status.HTTP_200_OK)
        self.assertEqual(generation_evaluations.data, [])

    def test_staff_can_access_other_users_datasets_and_jobs(self):
        dataset_id = self._upload_csv(self.user_a)
        job = GenerationJob.objects.create(
            model_type=GenerationJob.ModelType.GAUSSIAN_COPULA,
            status=GenerationJob.Status.COMPLETED,
            created_by=self.user_a,
        )
        MLUtilityEvaluation.objects.create(
            generation_job=job,
            model_name="Gaussian Copula",
            target_column="target",
            task_type=MLUtilityEvaluation.TaskType.CLASSIFICATION,
            created_by=self.user_a,
        )
        staff_user = get_user_model().objects.create_user(
            username="staff", email="staff@example.com", password="staff-password-123", is_staff=True
        )
        self.assertTrue(staff_user.is_staff)
        self.assertEqual(MLUtilityEvaluation.objects.filter(created_by=self.user_a).count(), 1)
        self.client.force_authenticate(user=staff_user)

        dataset_response = self.client.get(reverse("institutional-dataset-list"))
        jobs_response = self.client.get(reverse("generation-job-list"))

        self.assertEqual(dataset_response.status_code, status.HTTP_200_OK)
        self.assertIn(dataset_id, [str(item["id"]) for item in dataset_response.data])
        self.assertEqual(jobs_response.status_code, status.HTTP_200_OK)
        self.assertIn(str(job.id), [str(item["id"]) for item in jobs_response.data])
        evaluation_response = self.client.get(reverse("ml-utility-list"))
        self.assertEqual(evaluation_response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(evaluation_response.data), 1)

    def test_unauthenticated_requests_rejected(self):
        self.client.credentials()  # clear auth
        for url_name in ["institutional-dataset-list", "generation-job-list",
                         "evaluation-list", "ml-utility-list"]:
            resp = self.client.get(reverse(url_name))
            self.assertIn(resp.status_code,
                          (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

    def test_upload_without_authorization_confirmation_rejected(self):
        self.client.force_authenticate(user=self.user_a)
        csv_bytes = b"x,y\n1,2\n3,4\n"
        upload = SimpleUploadedFile("data.csv", csv_bytes, content_type="text/csv")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": "data", "category": "institutional_generic",
             "authorization_confirmed": "false"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_upload_non_csv_extension_rejected(self):
        self.client.force_authenticate(user=self.user_a)
        upload = SimpleUploadedFile("malware.exe", b"a,b\n1,2\n", content_type="application/octet-stream")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": "bad", "category": "institutional_generic",
             "authorization_confirmed": "true"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_privacy_config_saved_and_returned_on_confirm_metadata(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_a)
        resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[ds_id]),
            {
                "column_overrides": {"x": "numerical", "y": "numerical", "z": "numerical"},
                "preprocessing_config": {"missing_strategy": "keep", "excluded_columns": []},
                "quasi_identifier_columns": ["x", "y"],
                "sensitive_attribute_columns": ["z"],
            },
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["quasi_identifier_columns"], ["x", "y"])
        self.assertEqual(resp.data["sensitive_attribute_columns"], ["z"])

        # Verify persisted
        ds = InstitutionalDataset.objects.get(id=ds_id)
        self.assertEqual(ds.quasi_identifier_columns, ["x", "y"])
        self.assertEqual(ds.sensitive_attribute_columns, ["z"])

    def test_eval_version_fields_populated_after_generation(self):
        self.client.force_authenticate(user=self.user_a)
        resp = self.client.post(
            reverse("generation-job-list"),
            {"model_type": "gaussian_copula", "num_rows": 20, "random_seed": 5},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        job_id = resp.data["id"]
        job = GenerationJob.objects.get(id=job_id)
        self.assertNotEqual(job.fidelity_eval_version, "")
        self.assertNotEqual(job.privacy_eval_version, "")

        out_path = Path(settings.PROJECT_ROOT) / job.output_file
        if out_path.exists():
            out_path.unlink()


class SecurityAndOwnershipTests(APITestCase):
    """Cross-user access, unsafe uploads, and privacy config enforcement tests."""

    def setUp(self):
        User = get_user_model()
        self.user_a = User.objects.create_user(
            username="user_a", email="a@example.com", password="pass-a-123"
        )
        self.user_b = User.objects.create_user(
            username="user_b", email="b@example.com", password="pass-b-456"
        )

    def _upload_csv(self, user, name="test.csv"):
        self.client.force_authenticate(user=user)
        csv_bytes = b"x,y,z\n1,2,3\n4,5,6\n7,8,9\n10,11,12\n"
        upload = SimpleUploadedFile(name, csv_bytes, content_type="text/csv")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": name, "category": "institutional_generic",
             "authorization_confirmed": "true"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        return resp.data["id"]

    def test_user_b_cannot_read_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.get(reverse("institutional-dataset-detail", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_delete_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.delete(reverse("institutional-dataset-detail", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)
        self.assertTrue(InstitutionalDataset.objects.filter(id=ds_id).exists())

    def test_user_b_cannot_preview_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.get(reverse("institutional-dataset-preview", args=[ds_id]))
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_confirm_metadata_on_user_a_dataset(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_b)
        resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[ds_id]),
            {"column_overrides": {"x": "numerical"}},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_b_cannot_access_user_a_generation_job(self):
        job = GenerationJob.objects.create(
            model_type=GenerationJob.ModelType.GAUSSIAN_COPULA,
            num_rows=20,
            status=GenerationJob.Status.COMPLETED,
            created_by=self.user_a,
        )
        job_id = str(job.id)

        self.client.force_authenticate(user=self.user_b)
        for url_name in [
            "generation-job-detail",
            "generation-job-preview",
            "generation-job-download",
            "generation-job-report-pdf",
        ]:
            resp = self.client.get(reverse(url_name, args=[job_id]))
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND,
                             msg=f"{url_name} should return 404 for user_b")

        list_resp = self.client.get(reverse("generation-job-list"))
        self.assertEqual(list_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(list_resp.data), 0)


    def test_unauthenticated_requests_rejected(self):
        self.client.credentials()
        for url_name in ["institutional-dataset-list", "generation-job-list",
                         "evaluation-list", "ml-utility-list"]:
            resp = self.client.get(reverse(url_name))
            self.assertIn(resp.status_code,
                          (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

    def test_upload_without_authorization_confirmation_rejected(self):
        self.client.force_authenticate(user=self.user_a)
        upload = SimpleUploadedFile("data.csv", b"x,y\n1,2\n3,4\n", content_type="text/csv")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": "data", "category": "institutional_generic",
             "authorization_confirmed": "false"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_upload_non_csv_extension_rejected(self):
        self.client.force_authenticate(user=self.user_a)
        upload = SimpleUploadedFile("malware.exe", b"a,b\n1,2\n",
                                    content_type="application/octet-stream")
        resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": "bad", "category": "institutional_generic",
             "authorization_confirmed": "true"},
            format="multipart",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_privacy_config_saved_and_returned_on_confirm_metadata(self):
        ds_id = self._upload_csv(self.user_a)
        self.client.force_authenticate(user=self.user_a)
        resp = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[ds_id]),
            {
                "column_overrides": {"x": "numerical", "y": "numerical", "z": "numerical"},
                "preprocessing_config": {"missing_strategy": "keep", "excluded_columns": []},
                "quasi_identifier_columns": ["x", "y"],
                "sensitive_attribute_columns": ["z"],
            },
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["quasi_identifier_columns"], ["x", "y"])
        self.assertEqual(resp.data["sensitive_attribute_columns"], ["z"])
        ds = InstitutionalDataset.objects.get(id=ds_id)
        self.assertEqual(ds.quasi_identifier_columns, ["x", "y"])
        self.assertEqual(ds.sensitive_attribute_columns, ["z"])

    def test_eval_version_fields_populated_after_generation(self):
        self.client.force_authenticate(user=self.user_a)
        resp = self.client.post(
            reverse("generation-job-list"),
            {"model_type": "gaussian_copula", "num_rows": 20, "random_seed": 5},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        job_id = resp.data["id"]
        job = GenerationJob.objects.get(id=job_id)
        self.assertNotEqual(job.fidelity_eval_version, "")
        self.assertNotEqual(job.privacy_eval_version, "")
        out_path = Path(settings.PROJECT_ROOT) / job.output_file
        if out_path.exists():
            out_path.unlink()

    def test_disclosure_protection_na_when_no_privacy_config(self):
        """Generic dataset with no quasi-identifiers configured must return
        disclosure_applicable=False in evaluation_json, not attempt student columns."""
        self.client.force_authenticate(user=self.user_a)
        lines = ["feature_a,feature_b,label"]
        for i in range(60):
            lines.append(f"{10 + i},{20 + i},{'X' if i % 2 == 0 else 'Y'}")
        upload = SimpleUploadedFile(
            "generic.csv", "\n".join(lines).encode(), content_type="text/csv"
        )
        ds_resp = self.client.post(
            reverse("institutional-dataset-list"),
            {"file": upload, "name": "generic", "category": "institutional_generic",
             "authorization_confirmed": "true"},
            format="multipart",
        )
        self.assertEqual(ds_resp.status_code, status.HTTP_201_CREATED)
        ds_id = ds_resp.data["id"]

        job_resp = self.client.post(
            reverse("generation-job-list"),
            {"dataset": ds_id, "model_type": "gaussian_copula",
             "num_rows": 30, "random_seed": 42},
            format="json",
        )
        self.assertEqual(job_resp.status_code, status.HTTP_201_CREATED)
        privacy = job_resp.data["evaluation_json"]["privacy"]
        self.assertFalse(privacy["disclosure_applicable"])
        self.assertIsNone(privacy["disclosure_protection"])
        self.assertFalse(privacy["is_formal_differential_privacy"])

        job_obj = GenerationJob.objects.get(id=job_resp.data["id"])
        out_path = Path(settings.PROJECT_ROOT) / job_obj.output_file
        if out_path.exists():
            out_path.unlink()
        self.client.delete(reverse("institutional-dataset-detail", args=[ds_id]))


class ResearchReliabilityWorkflowTests(APITestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(
            username="workflow_user", email="workflow@example.com", password="secure-password-123"
        )
        self.client.force_authenticate(user=self.user)
        self.dataset_ids = []

    def tearDown(self):
        for dataset in InstitutionalDataset.objects.filter(id__in=self.dataset_ids):
            path = Path(settings.PROJECT_ROOT) / dataset.file_path
            if path.exists():
                path.unlink()
            dataset.delete()

    def _upload(self):
        csv_text = (
            "record_id,region,condition,amount\n"
            "R001,north,low,10\n"
            "R002,NORTH,high,11\n"
            "R003, north ,low,12\n"
            "R004,south,high,13\n"
            "R005,south,low,14\n"
            "R006,north,high,1000\n"
        )
        upload = SimpleUploadedFile("workflow.csv", csv_text.encode(), content_type="text/csv")
        response = self.client.post(
            reverse("institutional-dataset-list"),
            {
                "file": upload,
                "name": "Generic workflow",
                "category": "institutional_generic",
                "authorization_confirmed": "true",
            },
            format="multipart",
        )
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.dataset_ids.append(response.data["id"])
        return response.data

    def _confirm(self, dataset, **overrides):
        payload = {
            "column_overrides": {
                "record_id": "id",
                "region": "categorical",
                "condition": "categorical",
                "amount": "numerical",
            },
            "metadata_version": dataset["metadata_version"],
            "direct_identifier_columns": ["record_id"],
            "quasi_identifier_columns": ["region"],
            "sensitive_attribute_columns": ["condition"],
            "privacy_excluded_columns": ["amount"],
            "preprocessing_config": {"missing_strategy": "keep", "excluded_columns": []},
            **overrides,
        }
        return self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[dataset["id"]]),
            payload,
            format="json",
        )

    def test_privacy_roles_outliers_categories_and_original_data_are_persisted(self):
        import pandas as pd
        from datasets.services.preprocessing_service import apply_preprocessing, apply_preprocessing_train_test

        dataset = self._upload()
        source_path = Path(settings.PROJECT_ROOT) / InstitutionalDataset.objects.get(id=dataset["id"]).file_path
        original_bytes = source_path.read_bytes()

        outlier_resp = self.client.get(
            reverse("institutional-dataset-outlier-details", args=[dataset["id"]])
        )
        self.assertEqual(outlier_resp.status_code, status.HTTP_200_OK)
        amount_outlier = next(item for item in outlier_resp.data["outliers"] if item["column"] == "amount")
        self.assertEqual(amount_outlier["detection_method"], "IQR (1.5 × IQR rule)")
        self.assertEqual(amount_outlier["outlier_count"], 1)
        self.assertEqual(amount_outlier["sample_values"], [1000.0])
        self.assertLess(amount_outlier["lower_bound"], amount_outlier["upper_bound"])

        category_resp = self.client.get(
            reverse("institutional-dataset-category-inconsistencies", args=[dataset["id"]])
        )
        self.assertEqual(category_resp.status_code, status.HTTP_200_OK)
        region_candidate = next(
            item for item in category_resp.data["inconsistencies"] if item["column"] == "region"
        )
        self.assertEqual(
            {item["value"] for item in region_candidate["variants"]},
            {"north", "NORTH", " north "},
        )
        self.assertFalse(any(item["column"] == "condition" for item in category_resp.data["inconsistencies"]))

        confirm = self._confirm(
            dataset,
            outlier_treatments=[
                {
                    "column": "amount",
                    "operation": "cap",
                    "lower_bound": amount_outlier["lower_bound"],
                    "upper_bound": amount_outlier["upper_bound"],
                }
            ],
            category_standardisations=[
                {"column": "region", "mapping": {"NORTH": "north", " north ": "north"}}
            ],
        )
        self.assertEqual(confirm.status_code, status.HTTP_200_OK, confirm.data)
        saved = InstitutionalDataset.objects.get(id=dataset["id"])
        self.assertEqual(saved.direct_identifier_columns, ["record_id"])
        self.assertEqual(saved.quasi_identifier_columns, ["region"])
        self.assertEqual(saved.sensitive_attribute_columns, ["condition"])
        self.assertEqual(saved.preprocessing_history[-1]["config"]["outlier_treatments"][0]["operation"], "cap")
        self.assertEqual(saved.preprocessing_history[-1]["config"]["category_standardisations"][0]["column"], "region")

        raw_df = pd.read_csv(source_path)
        processed, decisions = apply_preprocessing(raw_df, saved.preprocessing_config)
        self.assertEqual(len(processed), len(raw_df))
        self.assertLessEqual(processed["amount"].max(), amount_outlier["upper_bound"])
        self.assertEqual(processed["region"].nunique(), 2)
        self.assertEqual(decisions["outlier_treatments_applied"][0]["operation"], "cap")
        self.assertEqual(source_path.read_bytes(), original_bytes)

        remove_df, remove_decisions = apply_preprocessing(
            raw_df,
            {
                "outlier_treatments": [
                    {
                        "column": "amount",
                        "operation": "remove_rows",
                        "lower_bound": amount_outlier["lower_bound"],
                        "upper_bound": amount_outlier["upper_bound"],
                    }
                ]
            },
        )
        self.assertEqual(len(remove_df), len(raw_df) - 1)
        self.assertEqual(remove_decisions["rows_removed_by_outlier_treatment"], 1)
        self.assertEqual(source_path.read_bytes(), original_bytes)

        train_processed, holdout_processed = apply_preprocessing_train_test(
            raw_df,
            raw_df.iloc[[5]],
            {
                "outlier_treatments": [
                    {
                        "column": "amount",
                        "operation": "remove_rows",
                        "lower_bound": amount_outlier["lower_bound"],
                        "upper_bound": amount_outlier["upper_bound"],
                    }
                ]
            },
        )
        self.assertEqual(len(train_processed), len(raw_df) - 1)
        self.assertEqual(len(holdout_processed), 1)
        self.assertEqual(holdout_processed["amount"].iloc[0], 1000)

    def test_invalid_columns_overlaps_and_stale_dataset_version_are_rejected(self):
        dataset = self._upload()
        invalid = self._confirm(dataset, direct_identifier_columns=["missing_column"])
        self.assertEqual(invalid.status_code, status.HTTP_400_BAD_REQUEST)

        overlap = self._confirm(dataset, sensitive_attribute_columns=["region"])
        self.assertEqual(overlap.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("privacy_configuration", overlap.data)

        valid = self._confirm(dataset)
        self.assertEqual(valid.status_code, status.HTTP_200_OK)
        stale = self._confirm(dataset)
        self.assertEqual(stale.status_code, status.HTTP_409_CONFLICT)

    def test_category_suggestion_can_be_rejected_without_automatic_merging(self):
        import pandas as pd
        from datasets.services.preprocessing_service import apply_preprocessing

        dataset = self._upload()
        response = self.client.get(
            reverse("institutional-dataset-category-inconsistencies", args=[dataset["id"]])
        )
        self.assertTrue(any(item["column"] == "region" for item in response.data["inconsistencies"]))
        confirmed = self._confirm(dataset, category_standardisations=[])
        self.assertEqual(confirmed.status_code, status.HTTP_200_OK, confirmed.data)
        saved = InstitutionalDataset.objects.get(id=dataset["id"])
        self.assertEqual(saved.preprocessing_config["category_standardisations"], [])

        source_path = Path(settings.PROJECT_ROOT) / InstitutionalDataset.objects.get(id=dataset["id"]).file_path
        original = pd.read_csv(source_path)
        processed, _ = apply_preprocessing(original, saved.preprocessing_config)
        self.assertEqual(processed["region"].nunique(), original["region"].nunique())

    def test_experiment_preserves_privacy_preprocessing_and_metadata_snapshots(self):
        dataset = self._upload()
        confirmed = self._confirm(
            dataset,
            outlier_treatments=[{"column": "amount", "operation": "retain"}],
        )
        self.assertEqual(confirmed.status_code, status.HTTP_200_OK, confirmed.data)
        version = confirmed.data["metadata_version"]

        with patch("datasets.views.run_generation_experiment_task.delay"):
            created = self.client.post(
                reverse("generation-job-list"),
                {
                    "dataset": dataset["id"],
                    "metadata_version": version,
                    "model_type": "gaussian_copula",
                    "num_rows": 20,
                },
                format="json",
            )
        self.assertEqual(created.status_code, status.HTTP_201_CREATED)
        self.assertEqual(created.data["metadata_version"], version)
        self.assertEqual(created.data["privacy_config_snapshot"]["quasi_identifier_columns"], ["region"])
        self.assertEqual(created.data["preprocessing_config_snapshot"]["outlier_treatments"][0]["operation"], "retain")

        current_dataset = InstitutionalDataset.objects.get(id=dataset["id"])
        changed = self.client.post(
            reverse("institutional-dataset-confirm-metadata", args=[dataset["id"]]),
            {
                "metadata_version": version,
                "column_overrides": current_dataset.column_overrides,
                "direct_identifier_columns": current_dataset.direct_identifier_columns,
                "quasi_identifier_columns": ["condition"],
                "sensitive_attribute_columns": ["region"],
                "privacy_excluded_columns": ["amount"],
                "preprocessing_config": {
                    **current_dataset.preprocessing_config,
                    "missing_strategy": "impute_median_mode",
                },
            },
            format="json",
        )
        self.assertEqual(changed.status_code, status.HTTP_200_OK, changed.data)

        job = GenerationJob.objects.get(id=created.data["id"])
        self.assertEqual(job.metadata_version, version)
        self.assertEqual(job.privacy_config_snapshot["quasi_identifier_columns"], ["region"])
        self.assertEqual(job.preprocessing_config_snapshot["missing_strategy"], "keep")
