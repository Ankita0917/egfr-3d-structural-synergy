export async function loadResidues(url = "/6duk_residues.json") {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load residues: ${res.status}`);
  }
  return res.json();
}

export function findNearestResidue(residues, point) {
  if (!residues?.length || !point) return null;

  let closest = null;
  let minDistSq = Infinity;

  for (const r of residues) {
    const dx = r.x - point.x;
    const dy = r.y - point.y;
    const dz = r.z - point.z;
    const distSq = dx * dx + dy * dy + dz * dz;

    if (distSq < minDistSq) {
      minDistSq = distSq;
      closest = r;
    }
  }

  return {
    ...closest,
    distance: Math.sqrt(minDistSq),
  };
}