import "@testing-library/jest-dom/vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, beforeEach, vi } from "vitest";
import App from "../App";
import { LoginPage } from "../pages/LoginPage";
import { RegisterPage } from "../pages/RegisterPage";

function renderWithQuery(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("Authentication & Protected Routing", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("redirects unauthenticated users to the login page", () => {
    renderWithQuery(<App />);
    expect(screen.getByText(/Sign in to SynthLab/i)).toBeInTheDocument();
  });

  it("toggles password visibility and validates empty login form", async () => {
    const onAuth = vi.fn();
    renderWithQuery(
      <MemoryRouter>
        <LoginPage onAuthenticated={onAuth} />
      </MemoryRouter>
    );

    const pwInput = screen.getByLabelText("Password") as HTMLInputElement;
    expect(pwInput.type).toBe("password");

    fireEvent.click(screen.getByLabelText("Show Password"));
    expect(pwInput.type).toBe("text");

    fireEvent.click(screen.getByRole("button", { name: /Sign In/i }));
    await waitFor(() => {
      expect(screen.getByText(/Username or email is required/i)).toBeInTheDocument();
    });
    expect(onAuth).not.toHaveBeenCalled();
  });

  it("validates registration password match and terms acceptance", async () => {
    const onAuth = vi.fn();
    renderWithQuery(
      <MemoryRouter>
        <RegisterPage onAuthenticated={onAuth} />
      </MemoryRouter>
    );

    fireEvent.change(screen.getByLabelText("Full Name"), { target: { value: "Jane Doe" } });
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "janedoe" } });
    fireEvent.change(screen.getByLabelText("Email Address"), { target: { value: "jane@example.com" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "password123" } });
    fireEvent.change(screen.getByLabelText("Confirm Password"), { target: { value: "different123" } });

    fireEvent.click(screen.getByRole("button", { name: /Create Account/i }));
    await waitFor(() => {
      expect(screen.getByText(/You must accept the terms and privacy notice/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: /Create Account/i }));
    await waitFor(() => {
      expect(screen.getByText(/Passwords do not match/i)).toBeInTheDocument();
    });
  });
});
