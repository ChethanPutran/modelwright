// The Workers editor's plan of a node (D23 §4.3), without React: the same rules the backend enforces
// (core/pipeline/compute/nodes.validate_plan), so the editor can show problems before saving. The backend checks again.

export const POOLS = ['gpu', 'cpu', 'deploy'];
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;

// A unit as the editor holds it, from a unit of GET /compute/nodes.
export function editableUnit(unit) {
  return {
    name: unit.name,
    gpus: [...(unit.gpus || [])],
    gpu_memory_fraction: unit.gpu_memory_fraction ?? null,
    cpu_cores: unit.cpu_cores ?? null,
    memory_gb: unit.memory_gb ?? null,
    pools: [...(unit.pools || [])],
    rate: unit.rate ?? null,
    desired: unit.desired || 'running',
    project_ids: [...(unit.project_ids || [])],
    environment: unit.environment || 'base',
  };
}

// The auto layout: one unit per GPU (pool gpu) plus one CPU unit (pool cpu), as the backend makes it.
export function autoLayout(gpus) {
  const units = [...gpus].sort((a, b) => a.index - b.index)
    .map((g) => editableUnit({ name: `gpu${g.index}`, gpus: [g.index], pools: ['gpu'] }));
  return [...units, editableUnit({ name: 'cpu0', pools: ['cpu'] })];
}

// A name for a new unit that no unit has yet: w0, w1, ...
export function nextName(units) {
  const taken = new Set(units.map((u) => u.name));
  let i = 0;
  while (taken.has(`w${i}`)) i += 1;
  return `w${i}`;
}

const positive = (v) => v === null || v === undefined || v === '' || Number(v) > 0;

// Every broken rule of the plan, as sentences (empty = valid).
export function planProblems(node, units) {
  const problems = [];
  const known = new Set((node.gpus || []).map((g) => g.index));
  const seen = new Set();
  const users = new Map();
  for (const unit of units) {
    if (!NAME_RE.test(unit.name || '')) problems.push(`"${unit.name}" is not a valid unit name (letters, digits, . _ -)`);
    if (seen.has(unit.name)) problems.push(`unit ${unit.name} is listed twice`);
    seen.add(unit.name);
    const missing = unit.gpus.filter((i) => known.size && !known.has(i));
    if (missing.length) problems.push(`unit ${unit.name} uses GPU ${missing.join(', ')}, which ${node.id} does not have`);
    const fraction = unit.gpu_memory_fraction;
    if (fraction !== null && fraction !== undefined && fraction !== '' && !(Number(fraction) > 0 && Number(fraction) <= 1)) {
      problems.push(`unit ${unit.name}: the GPU memory share must be more than 0 and at most 1`);
    }
    for (const [key, label] of [['cpu_cores', 'CPU cores'], ['memory_gb', 'memory']]) {
      if (!positive(unit[key])) problems.push(`unit ${unit.name}: ${label} must be more than 0`);
    }
    if (unit.rate !== null && unit.rate !== undefined && unit.rate !== '' && !(Number(unit.rate) >= 0)) {
      problems.push(`unit ${unit.name}: the rate cannot be negative`);
    }
    if (unit.environment && !NAME_RE.test(unit.environment.trim())) {
      problems.push(`unit ${unit.name}: "${unit.environment}" is not a valid environment name`);
    }
    if (unit.desired === 'running') unit.gpus.forEach((i) => users.set(i, [...(users.get(i) || []), unit]));
  }
  [...users.entries()].sort((a, b) => a[0] - b[0]).forEach(([index, sharing]) => {
    if (sharing.length < 2) return;
    const names = sharing.map((u) => u.name).join(', ');
    if (!node.allow_gpu_sharing) {
      problems.push(`GPU ${index} is used by ${names}; turn on GPU sharing for ${node.id} to allow this`);
      return;
    }
    const total = sharing.reduce((sum, u) => sum + (Number(u.gpu_memory_fraction) || 1), 0);
    if (total > 1 + 1e-9) {
      problems.push(`GPU ${index} is shared by ${names} with memory shares summing to ${Math.round(total * 100) / 100}; they must sum to 1 or less (a unit without a share counts as 1)`);
    }
  });
  return problems;
}

// The body of PUT /compute/nodes/{id}/units: numbers as numbers, blanks as null.
export function unitSpecs(units) {
  const num = (v) => (v === null || v === undefined || v === '' ? null : Number(v));
  return units.map((u) => ({
    name: u.name,
    gpus: [...u.gpus].sort((a, b) => a - b),
    gpu_memory_fraction: num(u.gpu_memory_fraction),
    cpu_cores: num(u.cpu_cores),
    memory_gb: num(u.memory_gb),
    pools: POOLS.filter((p) => u.pools.includes(p)),
    rate: num(u.rate),
    desired: u.desired,
    project_ids: [...new Set((u.project_ids || []).filter(Boolean))],
    environment: (u.environment || '').trim() || 'base',
  }));
}
