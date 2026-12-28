import { useEffect } from "react";
import { useSelector } from "react-redux";
import { useLocation, useNavigate } from "react-router-dom";

import Button from "../../components/ui/Button";
import HeroBackground from "../../assets/background.jpg";
import { useAuthModal } from "../../context/AuthModalContext";

export default function LandingPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const isAuthenticated = useSelector((state) => state.auth.isAuthenticated);
  const { openLogin, openRegister } = useAuthModal();

  useEffect(() => {
    const authModal = location.state?.authModal;
    if (!authModal) return;

    if (authModal === "register") openRegister();
    else openLogin();

    navigate(location.pathname, { replace: true, state: null });
  }, [location, navigate, openLogin, openRegister]);

  const handleStartCreating = () => {
    if (isAuthenticated) navigate("/views/workflows");
    else openLogin();
  };

  return (
    <section
      className="relative flex-1 min-h-[calc(100svh-64px)] flex items-end sm:items-center bg-cover bg-center"
      style={{ backgroundImage: `url(${HeroBackground})` }}
    >
      {/* Soft editorial scrim so text stays sharp and legible on mobile & desktop */}
      <div
        aria-hidden="true"
        className="absolute inset-0 bg-gradient-to-t from-surface/92 via-surface/70 to-surface/20 sm:bg-gradient-to-r sm:from-surface/85 sm:via-surface/50 sm:to-transparent"
      />

      <div className="relative z-10 w-full max-w-xl px-5 py-10 sm:py-16 sm:px-[clamp(1.5rem,1rem+3vw,5rem)]">
        <h1 className="font-serif text-[clamp(2rem,1.4rem+3.2vw,3.75rem)] leading-[1.12] text-foreground mb-4 sm:mb-6">
          Design spaces that feel inviting.
        </h1>

        <p className="text-foreground/85 text-base sm:text-lg leading-relaxed mb-7 sm:mb-8 max-w-md">
          Generate interior concepts, replace furniture with real catalog products, and explore AI workflows built for interior design.
        </p>

        <div className="flex flex-col sm:flex-row gap-3">
          <Button size="lg" onClick={handleStartCreating} className="w-full sm:w-auto py-3.5 sm:py-3">
            Start Creating
          </Button>
          {isAuthenticated && (
            <Button
              size="lg"
              variant="outline"
              onClick={() => navigate("/views/workflows/furniture-replace")}
              className="w-full sm:w-auto py-3.5 sm:py-3 bg-surface/65 backdrop-blur-xs"
            >
              Furniture Replace
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}
