import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Link, useNavigate } from "react-router-dom";
import { registerUser } from "../api";
import { AuthField, PasswordField } from "../components/auth/AuthFields";
import { AuthLayout } from "../components/auth/AuthLayout";

const registerSchema = z
  .object({
    full_name: z.string().min(2, "Full name must be at least 2 characters."),
    username: z.string().min(3, "Username must be at least 3 characters."),
    email: z.string().email("Please enter a valid email address."),
    password: z.string().min(12, "Password must be at least 12 characters."),
    confirm_password: z.string().min(12, "Please confirm your password."),
    terms_accepted: z.literal(true, {
      message: "You must accept the terms and privacy notice.",
    }),
  })
  .refine((data) => data.password === data.confirm_password, {
    message: "Passwords do not match.",
    path: ["confirm_password"],
  });

type RegisterValues = z.infer<typeof registerSchema>;

interface RegisterPageProps {
  onAuthenticated: (username: string, rememberMe: boolean, expiresAt: string) => void;
}

export function RegisterPage({ onAuthenticated }: RegisterPageProps) {
  const [serverError, setServerError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const navigate = useNavigate();

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<RegisterValues>({
    resolver: zodResolver(registerSchema),
  });

  async function onSubmit(values: RegisterValues) {
    setServerError(null);
    setSuccessMsg(null);
    try {
      const res = await registerUser(values);
      setSuccessMsg("Account created successfully. Redirecting to dashboard...");
      onAuthenticated(res.user.username, true, res.expires_at);
      navigate("/dashboard", { replace: true });
    } catch (err) {
      setServerError(err instanceof Error ? err.message : "Registration failed.");
    }
  }

  return (
    <AuthLayout
      title="Create Researcher Account"
      subtitle="Register for authorized synthetic data generation and evaluation"
    >
      <form onSubmit={handleSubmit(onSubmit)} className="space-y-3.5">
        <AuthField
          id="full_name"
          label="Full Name"
          placeholder="e.g. Jane Doe"
          error={errors.full_name?.message}
          {...register("full_name")}
        />
        <AuthField
          id="reg_username"
          label="Username"
          placeholder="e.g. jdoe"
          error={errors.username?.message}
          {...register("username")}
        />
        <AuthField
          id="reg_email"
          label="Email Address"
          type="email"
          placeholder="name@university.ac.ke"
          error={errors.email?.message}
          {...register("email")}
        />
        <PasswordField
          id="reg_password"
          label="Password"
          placeholder="Minimum 12 characters"
          error={errors.password?.message}
          {...register("password")}
        />
        <PasswordField
          id="confirm_password"
          label="Confirm Password"
          placeholder="Re-enter password"
          error={errors.confirm_password?.message}
          {...register("confirm_password")}
        />

        <div>
          <label className="flex items-start gap-2 text-xs text-slate-600 cursor-pointer">
            <input type="checkbox" {...register("terms_accepted")} className="mt-0.5 rounded border-slate-300" />
            <span>
              I accept the platform terms of use and institutional data protection notice.
            </span>
          </label>
          {errors.terms_accepted && (
            <p className="text-xs text-rose-600 mt-1">{errors.terms_accepted.message}</p>
          )}
        </div>

        {serverError && (
          <div role="alert" className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs">
            {serverError}
          </div>
        )}
        {successMsg && (
          <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs">
            {successMsg}
          </div>
        )}

        <button
          type="submit"
          disabled={isSubmitting}
          className="w-full py-2.5 bg-teal-600 hover:bg-teal-700 text-white font-semibold rounded-lg text-sm transition disabled:opacity-60 cursor-pointer"
        >
          {isSubmitting ? "Creating account..." : "Create Account"}
        </button>
      </form>

      <p className="mt-5 text-center text-xs text-slate-600">
        Already have an account?{" "}
        <Link to="/login" className="text-teal-600 font-semibold hover:underline">
          Sign in
        </Link>
      </p>
    </AuthLayout>
  );
}
