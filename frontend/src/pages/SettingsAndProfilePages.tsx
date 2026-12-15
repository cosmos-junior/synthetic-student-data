import { useState, type FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { API_BASE, changePassword, fetchProfile } from "../api";
import { PasswordField } from "../components/auth/AuthFields";

export function SettingsPage() {
  const docsUrl = API_BASE.replace(/\/api\/?$/, "/api/docs/");
  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Platform Settings</h1>
        <p className="text-sm text-slate-500">
          API configuration, documentation links, and institutional data governance controls.
        </p>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4 text-sm">
        <div>
          <div className="text-xs font-semibold uppercase text-slate-500">Backend API Base URL</div>
          <code className="block mt-1 px-3 py-2 rounded bg-slate-100 text-slate-800">{API_BASE}</code>
        </div>
        <div>
          <div className="text-xs font-semibold uppercase text-slate-500">OpenAPI / Swagger Documentation</div>
          <a
            href={docsUrl}
            target="_blank"
            rel="noreferrer"
            className="inline-block mt-1 text-teal-600 font-medium hover:underline"
          >
            {docsUrl}
          </a>
        </div>
        <div className="border-t border-slate-100 pt-4 text-xs text-slate-600 space-y-1">
          <p>
            <strong>Data Protection Controls:</strong> Token-authenticated endpoints with rate limiting, per-user
            dataset &amp; experiment ownership isolation, private server-side file storage, CSV formula-injection
            neutralization, and audit logging.
          </p>
        </div>
      </div>
    </div>
  );
}

export function ProfilePage({
  token,
  rememberMe,
  onTokenRotated,
  onLogout,
}: {
  token: string;
  rememberMe: boolean;
  onTokenRotated: (expiresAt: string) => void;
  onLogout: () => void;
}) {
  const { data: profile, isLoading } = useQuery({
    queryKey: ["profile"],
    queryFn: () => fetchProfile(token),
  });

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [pwMsg, setPwMsg] = useState<string | null>(null);
  const [pwErr, setPwErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  async function handleChangePassword(e: FormEvent) {
    e.preventDefault();
    setPwMsg(null);
    setPwErr(null);
    setSaving(true);
    try {
      const res = await changePassword(token, {
        current_password: currentPassword,
        new_password: newPassword,
        confirm_password: confirmPassword,
        remember_me: rememberMe,
      });
      onTokenRotated(res.expires_at);
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      setPwMsg(res.detail);
    } catch (err) {
      setPwErr(err instanceof Error ? err.message : "Failed to update password.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="max-w-xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">User Profile &amp; Security</h1>
        <p className="text-sm text-slate-500">Authenticated researcher account details and password management.</p>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4 text-sm">
        {isLoading || !profile ? (
          <p className="text-slate-500">Loading profile...</p>
        ) : (
          <dl className="space-y-3">
            <div className="flex justify-between">
              <dt className="text-slate-500">Full Name</dt>
              <dd className="font-medium text-slate-900">{profile.full_name || "Not set"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Username</dt>
              <dd className="font-semibold text-slate-900">{profile.username}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Email</dt>
              <dd className="font-medium text-slate-900">{profile.email || "Not set"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Role</dt>
              <dd className="font-medium text-slate-900">{profile.is_staff ? "Administrator" : "Researcher"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Joined</dt>
              <dd className="text-slate-600">{new Date(profile.date_joined).toLocaleDateString()}</dd>
            </div>
          </dl>
        )}

        <button
          type="button"
          onClick={onLogout}
          className="px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
        >
          Sign Out &amp; Invalidate Token
        </button>
      </div>

      <form onSubmit={handleChangePassword} className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Change Password</h2>
        <PasswordField
          id="current_pw"
          label="Current Password"
          required
          value={currentPassword}
          onChange={(e) => setCurrentPassword(e.target.value)}
        />
        <PasswordField
          id="new_pw"
          label="New Password"
          required
          minLength={12}
          value={newPassword}
          onChange={(e) => setNewPassword(e.target.value)}
        />
        <PasswordField
          id="confirm_pw"
          label="Confirm New Password"
          required
          minLength={12}
          value={confirmPassword}
          onChange={(e) => setConfirmPassword(e.target.value)}
        />
        {pwErr && <div className="p-2.5 rounded bg-red-50 text-red-700 text-xs">{pwErr}</div>}
        {pwMsg && <div className="p-2.5 rounded bg-emerald-50 text-emerald-700 text-xs">{pwMsg}</div>}
        <button
          type="submit"
          disabled={saving}
          className="px-4 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold cursor-pointer"
        >
          {saving ? "Updating..." : "Update Password"}
        </button>
      </form>
    </div>
  );
}
