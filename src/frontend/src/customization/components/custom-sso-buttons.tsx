import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { BASE_URL_API } from "@/constants/constants";

type SsoProvider = { id: string; name: string };

/**
 * Renders one button per configured SSO provider. Returns null when SSO is
 * disabled or unreachable, so the caller can drop it into the login form
 * unconditionally.
 *
 * The endpoint is supplied by the OSS SSO plugin
 * (`langflow.sso_plugin`); when the plugin isn't loaded the request 404s and
 * we render nothing.
 */
export default function CustomSsoButtons(): JSX.Element | null {
  const [providers, setProviders] = useState<SsoProvider[]>([]);

  useEffect(() => {
    let cancelled = false;
    fetch(`${BASE_URL_API}sso/providers`, { credentials: "same-origin" })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (!cancelled && data && Array.isArray(data.providers)) {
          setProviders(data.providers);
        }
      })
      .catch(() => {
        // Plugin not installed or backend unreachable; stay invisible.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (providers.length === 0) {
    return null;
  }

  return (
    <div className="mt-3 flex w-full flex-col gap-2">
      <div className="my-1 flex items-center gap-2 text-xs text-muted-foreground">
        <div className="h-px flex-1 bg-border" />
        <span>or</span>
        <div className="h-px flex-1 bg-border" />
      </div>
      {providers.map((provider) => (
        <Button
          key={provider.id}
          type="button"
          variant="outline"
          className="w-full"
          onClick={() => {
            window.location.href = `${BASE_URL_API}sso/login?provider=${encodeURIComponent(provider.id)}`;
          }}
        >
          Sign in with {provider.name}
        </Button>
      ))}
    </div>
  );
}
