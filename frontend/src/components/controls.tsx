import { useId } from "react";
import type { ReactNode } from "react";

import { useRadioGroup } from "./useRadioGroup";

// The few form controls the settings use, built to the WAI-ARIA patterns they are named after:
// a radio group (one tab stop, arrows move and select) and a switch.

interface SegmentedProps<T extends string | number> {
  label: string;
  value: T;
  options: readonly { value: T; label: string; hint?: string }[];
  onChange: (value: T) => void;
}

export function Segmented<T extends string | number>({ label, value, options, onChange }: SegmentedProps<T>) {
  const id = useId();
  const group = useRadioGroup(
    options.length,
    options.findIndex((o) => o.value === value),
    (index) => onChange(options[index].value),
  );
  return (
    <div role="radiogroup" aria-labelledby={id} className="flex flex-col gap-2">
      <span id={id} className="text-sm font-medium text-slate-200">
        {label}
      </span>
      <div className="flex flex-wrap gap-1.5">
        {options.map((o, index) => {
          const on = o.value === value;
          return (
            <button
              key={String(o.value)}
              ref={group.ref(index)}
              type="button"
              role="radio"
              aria-checked={on}
              tabIndex={group.tabIndex(index)}
              title={o.hint}
              onClick={() => onChange(o.value)}
              onKeyDown={(e) => group.onKeyDown(e, index)}
              className={`rounded-lg border px-3 py-1.5 text-sm transition-colors ${
                on
                  ? "border-accent-a bg-accent-a/10 text-slate-50 ring-1 ring-inset ring-accent-a/60"
                  : "border-white/10 bg-white/5 text-slate-300 hover:bg-white/10 hover:text-slate-50"
              }`}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

interface SwitchProps {
  label: string;
  description?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

export function Switch({ label, description, checked, onChange }: SwitchProps) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <span id={id} className="text-sm font-medium text-slate-200">
          {label}
        </span>
        {description && <p className="text-xs text-slate-400">{description}</p>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-labelledby={id}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-6 w-11 shrink-0 rounded-full border transition-colors ${
          checked ? "border-accent-a bg-accent-a/60" : "border-white/20 bg-white/10"
        }`}
      >
        <span
          aria-hidden="true"
          className={`absolute top-0.5 h-4 w-4 rounded-full bg-slate-50 transition-all ${
            checked ? "left-6" : "left-1"
          }`}
        />
        <span className="sr-only">{checked ? "on" : "off"}</span>
      </button>
    </div>
  );
}

export function Field({ children }: { children: ReactNode }) {
  return <div className="flex flex-col gap-4">{children}</div>;
}
