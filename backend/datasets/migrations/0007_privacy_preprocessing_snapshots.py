from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("datasets", "0006_add_privacy_config_and_eval_versions"),
    ]

    operations = [
        migrations.AddField(
            model_name="institutionaldataset",
            name="direct_identifier_columns",
            field=models.JSONField(blank=True, default=list),
        ),
        migrations.AddField(
            model_name="institutionaldataset",
            name="preprocessing_history",
            field=models.JSONField(blank=True, default=list),
        ),
        migrations.AddField(
            model_name="generationjob",
            name="preprocessing_config_snapshot",
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name="generationjob",
            name="privacy_config_snapshot",
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name="generationjob",
            name="column_overrides_snapshot",
            field=models.JSONField(blank=True, default=dict),
        ),
    ]
