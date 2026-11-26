import { ApiError, api, errorMessage, setTokens } from "../../src/api/client";

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

afterEach(() => {
  vi.restoreAllMocks();
  setTokens(null);
});

describe("api client", () => {
  it("maps error envelopes to ApiError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(409, { error: { code: "conflict", message: "Already exists", details: {} } }),
    );
    await expect(api.post("/projects", { name: "x" })).rejects.toMatchObject({ status: 409, code: "conflict" });
  });

  it("formats validation errors field by field", () => {
    const err = new ApiError(422, "validation_error", "Request validation failed", {
      errors: [{ loc: ["body", "password"], msg: "too short" }],
    });
    expect(errorMessage(err)).toBe("password: too short");
  });

  it("refreshes the access token once on 401 and retries", async () => {
    setTokens({ access_token: "old", refresh_token: "r1", expires_in: 60 });
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse(401, { error: { code: "unauthorized", message: "expired" } }))
      .mockResolvedValueOnce(jsonResponse(200, { access_token: "new", refresh_token: "r2", expires_in: 60 }))
      .mockResolvedValueOnce(jsonResponse(200, { ok: true }));
    await expect(api.get("/auth/me")).resolves.toEqual({ ok: true });
    const retried = fetchMock.mock.calls[2][1] as RequestInit;
    expect((retried.headers as Record<string, string>).Authorization).toBe("Bearer new");
    expect(sessionStorage.getItem("driftlens.refresh")).toBe("r2");
  });

  it("sends uploads as multipart without forcing a JSON content type", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(201, { id: 1 }));
    const fd = new FormData();
    fd.append("file", new Blob(["a,b\n1,2"]), "d.csv");
    await api.upload("/projects/1/datasets/1/versions", fd);
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.body).toBe(fd);
    expect((init.headers as Record<string, string>)["Content-Type"]).toBeUndefined();
  });
});
