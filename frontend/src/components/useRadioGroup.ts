import { useRef } from "react";
import type { KeyboardEvent } from "react";

/**
 * The keyboard behaviour of a WAI-ARIA radio group, once, for every radio group in the app:
 * the group is ONE tab stop (the selected radio, or the first when nothing is selected), and the
 * arrow keys, Home and End move focus and selection together, wrapping at the ends.
 *
 * Give each radio `ref={group.ref(i)}`, `tabIndex={group.tabIndex(i)}` and
 * `onKeyDown={(e) => group.onKeyDown(e, i)}`.
 */
export function useRadioGroup(count: number, selected: number, select: (index: number) => void) {
  const refs = useRef<(HTMLElement | null)[]>([]);
  const move = (index: number) => {
    select(index);
    refs.current[index]?.focus();
  };
  return {
    ref: (index: number) => (element: HTMLElement | null) => {
      refs.current[index] = element;
    },
    tabIndex: (index: number): 0 | -1 => (index === (selected >= 0 ? selected : 0) ? 0 : -1),
    onKeyDown: (event: KeyboardEvent<HTMLElement>, index: number) => {
      let target: number | null = null;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") target = (index + 1) % count;
      else if (event.key === "ArrowLeft" || event.key === "ArrowUp") target = (index - 1 + count) % count;
      else if (event.key === "Home") target = 0;
      else if (event.key === "End") target = count - 1;
      if (target === null) return;
      event.preventDefault();
      move(target);
    },
  };
}
