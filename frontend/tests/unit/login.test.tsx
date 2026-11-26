import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../../src/hooks/useAuth";
import { Login } from "../../src/pages/Public";

afterEach(() => vi.restoreAllMocks());

it("shows the server's error when sign-in fails", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(
    JSON.stringify({ error: { code: "unauthorized", message: "Incorrect email or password" } }),
    { status: 401, headers: { "Content-Type": "application/json" } },
  ));
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter><AuthProvider><Login /></AuthProvider></MemoryRouter>
    </QueryClientProvider>,
  );
  await userEvent.type(screen.getByLabelText("Email"), "a@b.co");
  await userEvent.type(screen.getByLabelText("Password"), "wrong-password-1");
  await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect email or password");
});
