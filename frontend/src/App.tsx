import { useCallback, useEffect, useState, type ReactNode } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AUTH_EXPIRED_EVENT, COOKIE_AUTH_TOKEN, logoutUser, refreshAuthToken } from "./api";
import { Layout } from "./components/Layout";
import { ErrorBoundary } from "./components/common/ErrorBoundary";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { GeneratePage } from "./pages/GeneratePage";
import { LoginPage } from "./pages/LoginPage";
import { MlUtilityPage } from "./pages/MlUtilityPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PrivacyPage } from "./pages/PrivacyPage";
import { RegisterPage } from "./pages/RegisterPage";
import { ReportsPage } from "./pages/ReportsPage";
import { ProfilePage, SettingsPage } from "./pages/SettingsAndProfilePages";
import { UploadDatasetPage } from "./pages/UploadDatasetPage";

function getStoredToken(): string | null {
  localStorage.removeItem("auth_token");
  sessionStorage.removeItem("auth_token");
  return localStorage.getItem("auth_session") === "1" || sessionStorage.getItem("auth_session") === "1"
    ? COOKIE_AUTH_TOKEN
    : null;
}

function getStoredUser(): string {
  return localStorage.getItem("auth_user") || sessionStorage.getItem("auth_user") || "";
}

function getStoredTokenExpiry(): string | null {
  return localStorage.getItem("auth_expires_at") || sessionStorage.getItem("auth_expires_at");
}

function getTokenStorage(): Storage {
  return localStorage.getItem("auth_session") === "1" ? localStorage : sessionStorage;
}

function clearStoredAuth(): void {
  for (const storage of [localStorage, sessionStorage]) {
    storage.removeItem("auth_token");
    storage.removeItem("auth_session");
    storage.removeItem("auth_user");
    storage.removeItem("auth_expires_at");
  }
}

function ProtectedRoute({ token, children }: { token: string | null; children: ReactNode }) {
  if (!token) {
    return <Navigate to="/login" replace />;
  }
  return <>{children}</>;
}

export function App() {
  const [token, setToken] = useState<string | null>(getStoredToken);
  const [username, setUsername] = useState<string>(getStoredUser);
  const [tokenExpiresAt, setTokenExpiresAt] = useState<string | null>(getStoredTokenExpiry);
  const [rememberMe, setRememberMe] = useState<boolean>(
    localStorage.getItem("auth_session") === "1"
  );

  const clearAuthState = useCallback(() => {
    clearStoredAuth();
    setToken(null);
    setUsername("");
    setTokenExpiresAt(null);
  }, []);

  const handleAuthenticated = useCallback((user: string, shouldRemember: boolean, expiresAt: string) => {
    const storage = shouldRemember ? localStorage : sessionStorage;
    const other = shouldRemember ? sessionStorage : localStorage;
    other.removeItem("auth_token");
    other.removeItem("auth_session");
    other.removeItem("auth_user");
    other.removeItem("auth_expires_at");
    storage.setItem("auth_session", "1");
    storage.setItem("auth_user", user);
    storage.setItem("auth_expires_at", expiresAt);
    setToken(COOKIE_AUTH_TOKEN);
    setUsername(user);
    setTokenExpiresAt(expiresAt);
    setRememberMe(shouldRemember);
  }, []);

  const handleTokenRotated = useCallback((expiresAt: string) => {
    const storage = getTokenStorage();
    storage.setItem("auth_session", "1");
    storage.setItem("auth_expires_at", expiresAt);
    setTokenExpiresAt(expiresAt);
  }, []);

  useEffect(() => {
    window.addEventListener(AUTH_EXPIRED_EVENT, clearAuthState);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, clearAuthState);
  }, [clearAuthState]);

  useEffect(() => {
    if (!token || !tokenExpiresAt) return;
    const expiry = Date.parse(tokenExpiresAt);
    if (!Number.isFinite(expiry)) return;

    const refreshDelay = Math.max(0, expiry - Date.now() - 60_000);
    const timer = window.setTimeout(() => {
      void refreshAuthToken(token, rememberMe)
        .then((response) => handleTokenRotated(response.expires_at))
        .catch(clearAuthState);
    }, refreshDelay);
    return () => window.clearTimeout(timer);
  }, [token, tokenExpiresAt, rememberMe, handleTokenRotated, clearAuthState]);

  const handleLogout = useCallback(async () => {
    if (token) {
      try {
        await logoutUser(token);
      } catch {
        // Clear local session even if token already expired
      }
    }
    clearAuthState();
  }, [token, clearAuthState]);

  const protectedShell = (page: ReactNode) => (
    <ProtectedRoute token={token}>
      <Layout username={username} onLogout={() => void handleLogout()}>
        {page}
      </Layout>
    </ProtectedRoute>
  );

  return (
    <ErrorBoundary>
    <BrowserRouter>
      <Routes>
        <Route
          path="/login"
          element={
            token ? (
              <Navigate to="/dashboard" replace />
            ) : (
              <LoginPage onAuthenticated={handleAuthenticated} />
            )
          }
        />
        <Route
          path="/register"
          element={
            token ? (
              <Navigate to="/dashboard" replace />
            ) : (
              <RegisterPage onAuthenticated={handleAuthenticated} />
            )
          }
        />
        <Route path="/" element={<Navigate to={token ? "/dashboard" : "/login"} replace />} />
        <Route path="/dashboard" element={protectedShell(<OverviewPage token={token!} />)} />
        <Route path="/datasets" element={protectedShell(<DatasetsPage token={token!} />)} />
        <Route path="/upload" element={protectedShell(<UploadDatasetPage token={token!} />)} />
        <Route path="/explorer" element={protectedShell(<DatasetExplorerPage token={token!} />)} />
        <Route path="/generate" element={protectedShell(<GeneratePage token={token!} />)} />
        <Route path="/evaluation" element={protectedShell(<EvaluationPage token={token!} />)} />
        <Route path="/privacy" element={protectedShell(<PrivacyPage token={token!} />)} />
        <Route path="/ml-utility" element={protectedShell(<MlUtilityPage token={token!} />)} />
        <Route path="/experiments" element={protectedShell(<ExperimentsPage token={token!} />)} />
        <Route path="/reports" element={protectedShell(<ReportsPage token={token!} />)} />
        <Route path="/settings" element={protectedShell(<SettingsPage />)} />
        <Route
          path="/profile"
          element={protectedShell(
            <ProfilePage
              token={token!}
              rememberMe={rememberMe}
              onTokenRotated={handleTokenRotated}
              onLogout={() => void handleLogout()}
            />
          )}
        />
        <Route path="*" element={<Navigate to={token ? "/dashboard" : "/login"} replace />} />
      </Routes>
    </BrowserRouter>
    </ErrorBoundary>
  );
}

export default App;
