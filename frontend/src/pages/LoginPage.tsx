import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Link, useNavigate } from "react-router-dom";
import { login } from "../api";
import { AuthField, PasswordField } from "../components/auth/AuthFields";
import { AuthLayout } from "../components/auth/AuthLayout";

const loginSchema = z.object({
  identifier: z.string().min(1, "Username or email is required."),
  password: z.string().min(1, "Password is required."),
  rememberMe: z.boolean().optional(),
});

type LoginValues = z.infer<typeof loginSchema>;

interface LoginPageProps {
  onAuthenticated: (username: string, rememberMe: boolean, expiresAt: string) => void;
}

export function LoginPage({ onAuthenticated }: LoginPageProps) {
  const [serverError, setServerError] = useState<string | null>(null);
  const navigate = useNavigate();

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<LoginValues>({
    resolver: zodResolver(loginSchema),
    defaultValues: { rememberMe: true },
  });

  async function onSubmit(values: LoginValues) {
    setServerError(null);
    try {
      const res = await login(values.identifier.trim(), values.password, Boolean(values.rememberMe));
      onAuthenticated(res.user.username, Boolean(values.rememberMe), res.expires_at);
      navigate("/dashboard", { replace: true });
    } catch (err) {
      setServerError(err instanceof Error ? err.message : "Authentication failed.");
    }
  }

  return (
    <AuthLayout
      title="Sign in to SynthLab"
      subtitle="Privacy-Aware Synthetic Tabular Data Research Platform"
    >
      <form onSubmit={handleSubmit(onSubmit)} className="space-y-4">
        <AuthField
          id="identifier"
          label="Username or Email"
          placeholder="researcher or name@university.ac.ke"
          error={errors.identifier?.message}
          {...register("identifier")}
        />

        <PasswordField
          id="password"
          label="Password"
          placeholder="Enter your password"
          error={errors.password?.message}
          {...register("password")}
        />

        <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
          <input type="checkbox" {...register("rememberMe")} className="rounded border-slate-300" />
          <span>Remember me on this device</span>
        </label>

        {serverError && (
          <div role="alert" className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs">
            {serverError}
          </div>
        )}

        <button
          type="submit"
          disabled={isSubmitting}
          className="w-full py-2.5 bg-teal-600 hover:bg-teal-700 text-white font-semibold rounded-lg text-sm transition disabled:opacity-60 cursor-pointer"
        >
          {isSubmitting ? "Signing in..." : "Sign In"}
        </button>
      </form>

      <p className="mt-5 text-center text-xs text-slate-600">
        Need a researcher account?{" "}
        <Link to="/register" className="text-teal-600 font-semibold hover:underline">
          Register here
        </Link>
      </p>
    </AuthLayout>
  );
}
