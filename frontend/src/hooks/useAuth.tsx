import { useQueryClient } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, hasSession, setLogoutHandler, setTokens } from "../api/client";
import type { TokenPair, User } from "../types/api";

interface AuthState {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, fullName: string) => Promise<void>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(hasSession());
  const qc = useQueryClient();

  const refreshUser = useCallback(async () => {
    setUser(await api.get<User>("/auth/me"));
  }, []);

  useEffect(() => {
    setLogoutHandler(() => {
      setUser(null);
      qc.clear();
    });
    if (!hasSession()) return;
    let active = true;
    api
      .get<User>("/auth/me")
      .then((u) => active && setUser(u))
      .catch(() => setTokens(null))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [qc]);

  const login = async (email: string, password: string) => {
    setTokens(await api.post<TokenPair>("/auth/login", { email, password }));
    await refreshUser();
  };

  const register = async (email: string, password: string, fullName: string) => {
    await api.post("/auth/register", { email, password, full_name: fullName });
    await login(email, password);
  };

  const logout = async () => {
    try {
      await api.post("/auth/logout");
    } finally {
      setTokens(null);
      setUser(null);
      qc.clear();
    }
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout, refreshUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
