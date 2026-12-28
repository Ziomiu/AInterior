import { useEffect, useState } from "react";
import axios from "axios";
import { useDispatch } from "react-redux";

import { useAuthModal } from "../context/AuthModalContext";
import { toaster } from "./ui/toaster";
import Button from "./ui/Button";
import Input from "./ui/Input";
import { loginSuccess } from "../features/auth/authSlice";

const isValidEmail = (email) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);

const initialForm = { first_name: "", last_name: "", email: "", password: "" };

export default function AuthModal() {
  const { mode, isOpen, close, openLogin, openRegister } = useAuthModal();
  const dispatch = useDispatch();

  const [form, setForm] = useState(initialForm);
  const [loading, setLoading] = useState(false);
  const [renderedMode, setRenderedMode] = useState(mode);

  if (mode !== renderedMode) {
    setRenderedMode(mode);
    setForm(initialForm);
  }

  const isLogin = renderedMode === "login";

  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (e) => {
      if (e.key === "Escape") close();
    };

    document.body.style.overflow = "hidden";
    document.addEventListener("keydown", handleKeyDown);

    return () => {
      document.body.style.overflow = "";
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen, close]);

  if (!isOpen) return null;

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    const { first_name, last_name, email, password } = form;

    if (!email || !password || (!isLogin && (!first_name || !last_name))) {
      toaster.create({
        title: "Missing fields",
        description: "Please fill in all the fields.",
        status: "warning",
      });
      return;
    }

    if (!isValidEmail(email)) {
      toaster.create({
        title: "Invalid email",
        description: "Please enter a valid email address.",
        status: "error",
      });
      return;
    }

    setLoading(true);

    try {
      if (isLogin) {
        const res = await axios.post("/api/auth/login", { email, password });
        const { access_token, first_name, last_name, email: userEmail, role } = res.data;

        localStorage.setItem("token", access_token);
        dispatch(
          loginSuccess({
            user: { first_name, last_name, email: userEmail, role },
            token: access_token,
          })
        );

        toaster.create({ title: "Logged in successfully", status: "success" });
      } else {
        await axios.post("/api/auth/register", { first_name, last_name, email, password, role: "user" });
        const loginRes = await axios.post("/api/auth/login", { email, password });
        const { access_token, first_name: registeredFirstName, last_name: registeredLastName, email: registeredEmail, role } = loginRes.data;

        localStorage.setItem("token", access_token);
        dispatch(
          loginSuccess({
            user: { first_name: registeredFirstName, last_name: registeredLastName, email: registeredEmail, role },
            token: access_token,
          })
        );

        toaster.create({ title: "Account created!", status: "success" });
      }

      close();
    } catch (error) {
      console.error(`${isLogin ? "Login" : "Registration"} error:`, error);

      const fallback = isLogin
        ? "Login failed. Please check your credentials and try again."
        : "Something went wrong. Try again.";

      const message =
        error?.response?.data?.detail === "Email already registered"
          ? "An account with this email already exists."
          : error?.response?.data?.detail || fallback;

      toaster.create({
        title: isLogin ? "Login failed" : "Registration failed",
        description: message,
        status: "error",
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-foreground/45 backdrop-blur-sm p-4 overflow-y-auto"
      onClick={close}
    >
      <div
        className="relative my-auto w-full max-w-md rounded-2xl bg-[#fbf9f4] shadow-2xl p-6 sm:p-10"
        onClick={(e) => e.stopPropagation()}
      >
        <button
          type="button"
          onClick={close}
          aria-label="Close"
          className="absolute top-3 right-3 w-10 h-10 inline-flex items-center justify-center rounded-full text-muted/70 hover:text-foreground hover:bg-foreground/5 transition-colors cursor-pointer text-2xl leading-none"
        >
          ×
        </button>

        <h2 className="font-serif text-2xl sm:text-3xl text-foreground mb-5 sm:mb-6 pr-8">{isLogin ? "Login" : "Sign Up"}</h2>

        <form onSubmit={handleSubmit} className="flex flex-col gap-4 sm:gap-5">
          {!isLogin && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="first_name" className="block text-sm text-foreground mb-1.5">
                  First Name
                </label>
                <Input
                  id="first_name"
                  name="first_name"
                  autoComplete="given-name"
                  value={form.first_name}
                  onChange={handleChange}
                />
              </div>
              <div>
                <label htmlFor="last_name" className="block text-sm text-foreground mb-1.5">
                  Last Name
                </label>
                <Input
                  id="last_name"
                  name="last_name"
                  autoComplete="family-name"
                  value={form.last_name}
                  onChange={handleChange}
                />
              </div>
            </div>
          )}

          <div>
            <label htmlFor="email" className="block text-sm text-foreground mb-1.5">
              Email
            </label>
            <Input
              id="email"
              name="email"
              type="email"
              autoComplete="email"
              value={form.email}
              onChange={handleChange}
            />
          </div>

          <div>
            <label htmlFor="password" className="block text-sm text-foreground mb-1.5">
              Password
            </label>
            <Input
              id="password"
              name="password"
              type="password"
              autoComplete={isLogin ? "current-password" : "new-password"}
              value={form.password}
              onChange={handleChange}
            />
          </div>

          <Button
            type="submit"
            variant="accent"
            disabled={loading}
            className="mt-2 w-full normal-case tracking-normal text-sm py-3"
          >
            {loading ? (isLogin ? "Logging in..." : "Signing up...") : isLogin ? "Login" : "Sign Up"}
          </Button>
        </form>

        <p className="text-sm text-center text-muted mt-6">
          {isLogin ? (
            <>
              Don't have an account?{" "}
              <button type="button" onClick={openRegister} className="text-accent font-semibold cursor-pointer hover:underline">
                Sign up
              </button>
            </>
          ) : (
            <>
              Already have an account?{" "}
              <button type="button" onClick={openLogin} className="text-accent font-semibold cursor-pointer hover:underline">
                Login
              </button>
            </>
          )}
        </p>
      </div>
    </div>
  );
}
