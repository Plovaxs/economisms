// The paint that refers to a `<HatchPattern id>` defined in the same page.
export function hatchUrl(id: string): string {
  return `url(#${id})`;
}
