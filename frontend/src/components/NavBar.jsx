import { useState } from "react";
import { useSelector } from "react-redux";
import { Link as RouterLink } from "react-router-dom";
import { LuKeyRound, LuMenu, LuX } from "react-icons/lu";

import Logo from "./ui/Logo";
import Button from "./ui/Button";
import { useAuthModal } from "../context/AuthModalContext";
import { useGemini } from "../context/GeminiContext";

const baseLinks = [
  { href: "/views/workflows", label: "Workflows" },
  { href: "/views/prompts", label: "Prompts" },
  { href: "/views/gallery", label: "Gallery" },
];

export default function Navbar() {
  const { isAuthenticated, user } = useSelector((state) => state.auth);
  const { openLogin } = useAuthModal();
  const { geminiReady, openModal: openGeminiModal } = useGemini();
  const [menuOpen, setMenuOpen] = useState(false);

  const navLinks = [...baseLinks];
  if (isAuthenticated && user?.role === "admin") {
    navLinks.push({ href: "/views/adminPanel", label: "Admin Panel" });
  }

  return (
    <nav className="sticky top-0 z-30 bg-background/95 backdrop-blur-md text-foreground px-4 sm:px-5 py-3 border-b border-foreground/10 shadow-sm">
      <div className="flex items-center justify-between gap-4">
        <RouterLink to="/views/landing" className="flex-shrink-0" onClick={() => setMenuOpen(false)}>
          <Logo />
        </RouterLink>

        {/* Desktop navigation */}
        <div className="hidden md:flex items-center gap-8 lg:gap-10">
          <div className="flex items-center gap-6 lg:gap-8">
            {navLinks.map(({ href, label }) => (
              <RouterLink
                key={href}
                to={href}
                className="text-muted hover:text-foreground no-underline font-sans text-sm uppercase tracking-wider transition-colors"
              >
                {label}
              </RouterLink>
            ))}
          </div>

          <div className="flex items-center gap-5">
            {isAuthenticated && (
              <button
                type="button"
                onClick={openGeminiModal}
                className="inline-flex items-center gap-1.5 text-muted hover:text-foreground font-sans text-sm uppercase tracking-wider transition-colors cursor-pointer"
                title="Configure optional Gemini API key"
              >
                <span className={`w-2 h-2 rounded-full ${geminiReady ? "bg-accent" : "bg-foreground/25"}`} />
                <LuKeyRound size={15} />
                <span>AI Key</span>
              </button>
            )}

            {isAuthenticated && (
              <RouterLink
                to="/views/account/logout"
                className="text-muted hover:text-foreground no-underline font-sans text-sm uppercase tracking-wider transition-colors"
              >
                Logout
              </RouterLink>
            )}

            {isAuthenticated ? (
              <RouterLink to="/views/workflows">
                <Button icon="+">New Project</Button>
              </RouterLink>
            ) : (
              <Button icon="+" onClick={openLogin}>
                New Project
              </Button>
            )}
          </div>
        </div>

        {/* Mobile controls */}
        <div className="flex md:hidden items-center gap-2">
          {!isAuthenticated && (
            <Button size="md" onClick={openLogin} className="normal-case tracking-normal text-xs px-3 py-2">
              Sign in
            </Button>
          )}
          <button
            type="button"
            aria-label={menuOpen ? "Close menu" : "Open menu"}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((prev) => !prev)}
            className="w-10 h-10 inline-flex items-center justify-center rounded-md border border-foreground/15 hover:bg-foreground/5 cursor-pointer"
          >
            {menuOpen ? <LuX size={20} /> : <LuMenu size={20} />}
          </button>
        </div>
      </div>

      {/* Mobile drawer */}
      {menuOpen && (
        <div className="md:hidden mt-3 pt-3 border-t border-foreground/10 flex flex-col gap-2">
          {navLinks.map(({ href, label }) => (
            <RouterLink
              key={href}
              to={href}
              onClick={() => setMenuOpen(false)}
              className="py-2.5 px-2 rounded-sm text-foreground/85 hover:bg-foreground/5 no-underline font-sans text-sm uppercase tracking-wider"
            >
              {label}
            </RouterLink>
          ))}
          {isAuthenticated && (
            <button
              type="button"
              onClick={() => { setMenuOpen(false); openGeminiModal(); }}
              className="py-2.5 px-2 rounded-sm text-left inline-flex items-center gap-2 text-foreground/85 hover:bg-foreground/5 font-sans text-sm uppercase tracking-wider cursor-pointer"
            >
              <span className={`w-2 h-2 rounded-full ${geminiReady ? "bg-accent" : "bg-foreground/25"}`} />
              <LuKeyRound size={15} />
              <span>AI Key</span>
            </button>
          )}
          <div className="pt-2 flex flex-col gap-2">
            {isAuthenticated ? (
              <>
                <RouterLink to="/views/workflows" onClick={() => setMenuOpen(false)}>
                  <Button icon="+" className="w-full">New Project</Button>
                </RouterLink>
                <RouterLink
                  to="/views/account/logout"
                  onClick={() => setMenuOpen(false)}
                  className="py-2 text-center text-muted hover:text-foreground no-underline font-sans text-xs uppercase tracking-wider"
                >
                  Logout
                </RouterLink>
              </>
            ) : (
              <Button icon="+" onClick={() => { setMenuOpen(false); openLogin(); }} className="w-full">
                New Project
              </Button>
            )}
          </div>
        </div>
      )}
    </nav>
  );
}
