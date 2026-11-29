import { useCallback, useState, type CSSProperties, type ReactNode } from "react";
import { ArrowsClockwise, Eye, Lightning, SquaresFour, UserPlus, Star } from "@phosphor-icons/react";
import type { Lens } from "../data";
import { LENS_META, pct } from "../model";

export function LensIcon({ lens, size = 14 }: { lens: Lens; size?: number }) {
  const p = { size, weight: "bold" as const, "aria-hidden": true };
  if (lens === "open_renewal") return <ArrowsClockwise {...p} />;
  if (lens === "new_field") return <SquaresFour {...p} />;
  if (lens === "new_buyer") return <UserPlus {...p} />;
  return <Eye {...p} />;
}

export function LensBadge({ lens, pre }: { lens: Lens; pre?: boolean }) {
  const m = LENS_META[lens];
  return (
    <span className="badge" style={{ "--lens": m.color } as CSSProperties} title={m.blurb}>
      <LensIcon lens={lens} size={11} />
      {lens === "new_buyer" && pre ? "Pre-medtech" : m.label}
    </span>
  );
}

export function Meter({ v, color, label, text }: { v: number | null; color?: string; label?: string; text?: string }) {
  return (
    <div className="meter" aria-label={label ? `${label}: ${text ?? pct(v)}` : undefined}>
      <div className="bar" aria-hidden>
        <div className="fill" style={{ width: `${Math.round((v ?? 0) * 100)}%`, background: color }} />
      </div>
      <span className="v">{text ?? pct(v)}</span>
    </div>
  );
}

export function Conf({ c }: { c: string | null }) {
  if (!c) return <span className="muted">–</span>;
  const n = c === "high" ? 3 : c === "medium" ? 2 : 1;
  return (
    <span className="conf" title={`Call-brief confidence: ${c}`}>
      <span className="dots" aria-hidden>
        {[0, 1, 2].map((k) => (
          <i key={k} className={k < n ? "on" : ""} />
        ))}
      </span>
      {c}
    </span>
  );
}

export function StarButton({ on, onClick, label }: { on: boolean; onClick: () => void; label: string }) {
  return (
    <button
      className="star"
      aria-pressed={on}
      aria-label={on ? `Remove ${label} from shortlist` : `Add ${label} to shortlist`}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
    >
      <Star size={16} weight={on ? "fill" : "regular"} />
    </button>
  );
}

export function EarlyWarning() {
  return (
    <span className="badge" style={{ "--lens": "var(--accent)" } as CSSProperties} title="Early warning: a call is likely before the usual window">
      <Lightning size={11} weight="fill" aria-hidden /> Early
    </span>
  );
}

// ---- tooltip that follows the pointer
export function useTooltip() {
  const [tip, setTip] = useState<{ x: number; y: number; content: ReactNode } | null>(null);
  const show = useCallback((e: { clientX: number; clientY: number }, content: ReactNode) => {
    setTip({ x: e.clientX, y: e.clientY, content });
  }, []);
  const hide = useCallback(() => setTip(null), []);
  const left = tip ? Math.max(8, Math.min(tip.x + 14, window.innerWidth - 310)) : 0;
  const top = tip
    ? Math.max(8, Math.min(tip.y + 14 > window.innerHeight - 80 ? tip.y - 70 : tip.y + 14, window.innerHeight - 72))
    : 0;
  const node = tip ? (
    <div className="tooltip" role="status" style={{ left, top }}>
      {tip.content}
    </div>
  ) : null;
  return { show, hide, node };
}
