import { useState, type ReactNode } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { logoutUser } from "./api";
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
  return localStorage.getItem("auth_token") || sessionStorage.getItem("auth_token");
}

function getStoredUser(): string {
  return localStorage.getItem("auth_user") || sessionStorage.getItem("auth_user") || "";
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

  function handleAuthenticated(newToken: string, user: string, rememberMe = true) {
    const storage = rememberMe ? localStorage : sessionStorage;
    const other = rememberMe ? sessionStorage : localStorage;
    other.removeItem("auth_token");
    other.removeItem("auth_user");
    storage.setItem("auth_token", newToken);
    storage.setItem("auth_user", user);
    setToken(newToken);
    setUsername(user);
  }

  function handleTokenRotated(newToken: string) {
    if (localStorage.getItem("auth_token")) {
      localStorage.setItem("auth_token", newToken);
    } else {
      sessionStorage.setItem("auth_token", newToken);
    }
    setToken(newToken);
  }

  async function handleLogout() {
    if (token) {
      try {
        await logoutUser(token);
      } catch {
        // Clear local session even if token already expired
      }
    }
    localStorage.removeItem("auth_token");
    localStorage.removeItem("auth_user");
    sessionStorage.removeItem("auth_token");
    sessionStorage.removeItem("auth_user");
    setToken(null);
    setUsername("");
  }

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
