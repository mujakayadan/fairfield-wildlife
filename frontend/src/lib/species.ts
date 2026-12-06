export interface SpeciesStyle {
  label: string;
  badgeClass: string;
  barClass: string;
  dotClass: string;
}

const SPECIES_STYLES: Record<string, SpeciesStyle> = {
  bobcat: {
    label: "Bobcat",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    barClass: "bg-amber-500",
    dotClass: "bg-amber-400",
  },
  deer: {
    label: "Deer",
    badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    barClass: "bg-emerald-500",
    dotClass: "bg-emerald-400",
  },
  opossum: {
    label: "Opossum",
    badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    barClass: "bg-sky-500",
    dotClass: "bg-sky-400",
  },
  raccoon: {
    label: "Raccoon",
    badgeClass: "bg-violet-500/15 text-violet-300 border-violet-500/30",
    barClass: "bg-violet-500",
    dotClass: "bg-violet-400",
  },
  squirrel: {
    label: "Squirrel",
    badgeClass: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    barClass: "bg-rose-500",
    dotClass: "bg-rose-400",
  },
};

const DEFAULT_STYLE: SpeciesStyle = {
  label: "Unknown",
  badgeClass: "bg-slate-500/15 text-slate-300 border-slate-500/30",
  barClass: "bg-slate-500",
  dotClass: "bg-slate-400",
};

export function getSpeciesStyle(species: string): SpeciesStyle {
  const key = species.trim().toLowerCase();
  const matched = SPECIES_STYLES[key];
  if (matched) {
    return matched;
  }
  return {
    ...DEFAULT_STYLE,
    label: species ? species.charAt(0).toUpperCase() + species.slice(1) : "Unknown",
  };
}
