# Architecture

Sculta is organized as a single pure-Rust geometry and language core surrounded by four thin runtime surfaces: a native CLI, a stdio MCP server, a universal WebAssembly npm package (`sculta` for Node, Cloudflare Workers, Edge, and browsers), and an opt-in HTTP microservice (`sculta-server`). Every surface delegates parsing, execution, invariant verification, rendering, and export to the same underlying crates so a modeling script produces identical geometry regardless of where it runs.

## Six crates, two membership tiers

The Cargo workspace splits six crates into two explicit tiers to protect compile times, binary size, and zero-dependency portability:

```mermaid
flowchart LR
  subgraph OptIn["Opt-In Workspace Crates (excluded from default-members)"]
    W["sculta-wasm (wasm32 + wasm-opt)"]
    SRV["sculta-server (HTTP/1.1)"]
    IMG["FROM scratch (< 5 MB musl)"]
    SRV --> IMG
  end
  subgraph Core["default-members (Core)"]
    CLI["sculta-cli (sculta)"]
    MCP["sculta-mcp (stdio MCP)"]
    LANG["sculta-lang (Pipe / DSL / GBNF)"]
    CORE["sculta-core (f64 PolyMesh + Invariants)"]
    CLI --> LANG
    MCP --> LANG
    LANG --> CORE
  end
  W -. "wasm-release" .-> LANG
  SRV -. "static-release" .-> LANG
```

### Default core (`default-members`)

- **`sculta-core`**: The double-precision (`f64`) polyhedral modeling kernel. It owns `PolyMesh` storage, semantic face/edge selectors, BVH-localized tolerance-guided CSG booleans with coplanar tie-breaking and perturbation retry, subdivision and bevel/shell/deform/curve/UV/remesh modifiers, the `Scene` transaction manager, `MeshInvariants`, the pure-Rust software PNG rasterizer and SVG orthographic drafter, the `Unit` model, and all native exporters/importers.
- **`sculta-lang`**: The language front end. It implements the `Sculta-Pipe` pipeline dialect, the line-oriented `Sculta-DSL` compact dialect, the embedded GBNF grammar (`grammar/sculta_pipe.gbnf`), and the compiled core and on-demand topic specifications.
- **`sculta-cli`**: The native command-line binary (`sculta`). It wires terminal flags and exit codes onto `sculta-lang` and `sculta-core` (including the `.blend` Blender bridge in `sculta-core::export`).
- **`sculta-mcp`**: The native stdio JSON-RPC 2.0 MCP server (`sculta-mcp`). It exposes exactly four tools (`eval`, `inspect`, `tx`, `export`) within the strict `< 800` `o200k` token budget (`723` tokens).

### Opt-in surfaces (excluded from `default-members`)

- **`sculta-wasm`**: Compiles `sculta-lang` and `sculta-core` to `wasm32-unknown-unknown` using `[profile.wasm-release]` (`opt-level = "z"`, full LTO, single codegen unit, stripped symbols, plus optional `wasm-opt -Oz`). The zero-dependency npm package `sculta` wraps this module across three conditional entry points: `lib/workerd.mjs` (zero-boilerplate Cloudflare Workers), `lib/edge.mjs` (pure Web-standard Edge/browser loader with automatic trap-recovery cache eviction), and `lib/index.mjs` (Node.js/Bun/Deno with lazy local file loading).
- **`sculta-server`**: A zero-dependency, multi-threaded HTTP/1.1 worker microservice built with `[profile.static-release]` (`lto = true`, `codegen-units = 1`, `strip = "symbols"`, `panic = "unwind"` preserved for per-request `catch_unwind`). While `Scene::new()` defaults to `allow_fs_import = true` and `max_statements = 4,096` for local CLI use, `sculta-server` hardens every request with `allow_fs_import = false`, `max_statements = 1,024`, a `16 MiB` request cap, a bounded worker queue (`workers * 8`), and 15-second socket timeouts.

## Inside the transactional kernel

Every script evaluation flows through the same deterministic lifecycle inside `sculta-lang` and `sculta-core`:

```mermaid
flowchart LR
  P["Pipe / DSL Script"] --> PARSE["sculta-lang Parser + GBNF"]
  PARSE --> SNAP["Scene: Push O(1) Arc CoW Snapshot"]
  SNAP --> EXEC["PolyMesh Ops & BVH CSG"]
  EXEC --> GATE{"MeshInvariants Gate (WT=ok, NM=0)"}
  GATE -- "strict fail / error" --> RB["Auto-Rollback (Restore Arc + Unit)"]
  RB --> SNAP
  GATE -- "pass" --> OBS["~100-tok Spatial Diff"]
  GATE -- "export" --> EXP["Unit-Aware GLB / STEP / 3MF / PNG / SVG"]
```

1. **Parsing**: `sculta-lang` parses either `Sculta-Pipe` or `Sculta-DSL` into operations against a `Scene`. Because the GBNF grammar is compiled directly into the crate, local LLM samplers and the parser stay aligned.
2. **Copy-on-write snapshotting**: Before executing statements, `Scene` pushes a lightweight `SceneSnapshot` onto its undo stack. Because every named part is held in a `BTreeMap<String, Arc<PolyMesh>>`, snapshotting shares immutable mesh buffers in `O(1)` time without copying vertex or face arrays. The snapshot also records `op_counter`, `last_modified`, and the active `Unit`.
3. **Polyhedral execution**: Operations create a new `PolyMesh` for the mutated part and replace only its `Arc<PolyMesh>` entry in the map while unmodified parts stay shared across snapshots, applying double-precision geometric transformations or BVH-localized booleans and propagating semantic face tags (`top`, `bottom`, `hole`, `bevel`, `side`).
4. **Post-evaluation invariant gate**: `MeshInvariants::compute` performs a single-pass half-edge grouping (a counting sort by vertex) and Union-Find component analysis to verify watertightness, non-manifold edge count, boundary edges, winding consistency, finite vertices, degenerate face count, signed volume, surface area, and compactness.
5. **Commit or automatic rollback**: If an operator errors or strict mode rejects any invariant, `Scene` pops the pre-evaluation snapshot and restores both geometry and unit state cleanly. Otherwise, it computes a concise delta against the previous state and returns the `~100`-token observation text alongside structured invariants.

## Localized booleans on a growing part

Agent-written parts are mostly long chains of small edits to one large mesh: 20–100 drilled holes, milled slots and pockets, bosses unioned onto a plate. Re-processing the whole part on every edit made each cut cost `O(part)`, so a chain of `n` cuts cost `O(n²)`. Two changes make the cost of a boolean scale with the edit rather than with the part:

- **Localized CSG** (`LocalPatch` in `boolean.rs`): the faces of `A` whose triangles meet a padded window around each connected component of the tool (an exact triangle/box SAT test), plus their edge neighbours, form the *patch*; everything else is kept verbatim. Only the patch runs through subdivision, classification and cleanup, with the patch boundary frozen so no cleanup pass may move or split it. The tool is classified against the patch and the kept faces in its ray corridor, and the run falls back if a ray would leave that corridor. The rebuilt patch is spliced back only after its seam is proven closed edge by edge and every seam vertex fan is a single disk. If cleanup next to that seam needed to move a frozen vertex, the boolean retries with the whole vertex one-ring of the touched faces, so no seam vertex is a corner of a split face. Otherwise it falls back to the whole-mesh path (exact, then the existing perturbation retries), so results are never less robust than before. Unchanged patch vertices are mapped back to their original vertices bit for bit.
- **Compact rebuilt faces**: a localized rebuild ends with Delaunay edge flips between coplanar triangles of one planar region (positions never move, so geometry and volume are exact). Fan triangulation otherwise leaves long slivers whose bounding boxes span the part, and every later cut, BVH query and certificate pays for them. Whole-mesh booleans keep their established triangulation.
- **Exact split step** (`split_tri_arrangement`, `cdt.rs`): each cut triangle is split by a constrained Delaunay triangulation of its exact intersection segments, and each region it bounds is classified once (including coplanar tie-break classification against overlapping coplanar faces of the other operand). Plane splitting instead carried every cut across the whole triangle to its edges, which left T-junctions in the neighbours, and repairing those dominated sequential cuts. Edge-crossing points are computed from the edge's lexicographically smaller endpoint, so neighbours and the tool get bit-identical points. Long edges near the tool are split into equal pieces by a rule that depends only on the edge, so the mesh stays graded to the tool size without new T-junctions. Anything the split cannot prove correct (planes meeting at a grazing angle, sub-weld intersection segments, dangling or crossing segments, failed constraint recovery, non-uniform coplanar coverage with no boundary cuts) falls back to the plane splitter for that triangle. If the mix of the two methods ever leaves a whole-mesh result open, the boolean reruns with the plane splitter alone before any perturbation retry, and it does the same when the incremental self-intersection check finds faces of the result passing through each other. On perturbation retries of a union, a tool nudge that detaches touching operands into an extra connected component is held only as a last-resort fallback so nudges that keep the operands merged are tried first.
- **Incremental self-intersection certificate** (`certify_from_operand`): strict mode proves every result free of self-intersections. A result now carries a certificate keyed to a fingerprint of its exact geometry. A boolean of a certified operand only tests pairs that involve its new faces, with the same predicate as the full check, and any change to the mesh invalidates the certificate.
- **Manifold certificate**: a localized splice proves its seam edges and the vertex fans it touches. Given a closed-manifold operand, the result is a closed manifold too, and it carries a second fingerprint-keyed certificate saying so. Whole-mesh results get it from the edge and fan checks that accept them. Recomputing invariants for a certified part skips the whole-mesh edge sort and vertex-fan pass; every other number is computed the same way.
- **No per-statement copies**: script values hold meshes behind a shared pointer, so `p = p | cut(...)` reads the part without copying it and stores the result without a second copy.

`bench/csg_bench.py` times eight multi-hole and sequential-cut workloads in `bench/csg/` against a baseline binary. `bench/csg_parity.py` checks that every script corpus in the repository gives the same topology, volume and bounding box as the baseline, and that `.glb` exports are deterministic. Results are in `bench/results/csg_bench_localized.json`.

## Progressive disclosure in the MCP agent loop

The MCP surface decouples everyday modeling from specialized geometry domains so coding agents do not pay prompt-token overhead for operators they rarely use:

```mermaid
flowchart LR
  AGENT["Coding Agent"] --> EVAL["eval(code, strict=true)"]
  AGENT --> INSP["inspect(topic?)"]
  AGENT --> TX["tx(checkpoint | rollback | undo | reset)"]
  INSP -. "0-tok preload" .-> TOPICS["Topic Specs (deform, curves, uv, remesh, scene)"]
  EVAL --> STATE["In-Memory Scene (Arc CoW)"]
  INSP --> STATE
  TX --> STATE
  STATE --> EXP["export(path, scene?) -> GLB / STEP / 3MF / BLEND / PNG / SVG"]
```

- The base tool catalog (`eval`, `inspect`, `tx`, `export`) carries only the compact `Sculta-Pipe` core grammar inside `eval`'s description (`723` `o200k` tokens total).
- Specialized domain capabilities (deformers and solidify, Bezier/NURBS curves, LSCM UV unwrapping and QEM decimation, Surface Nets remeshing and bisect, and multi-object glTF/Blender scene graphs) remain compiled inside `sculta-lang` at zero base-prompt cost and are fetched on demand through `inspect(topic)`.
- Explicit checkpoints (`tx` with `checkpoint`, `rollback`, `undo`, `reset`) complement per-evaluation auto-rollback, letting an agent branch a design safely before exporting meshes or 4-view visual renders.

## Unit-agnostic core with unit-aware boundaries

Internally, `sculta-core` treats all coordinates as unitless `f64` model units in a right-handed Z-up frame. `Scene.unit` defaults to meters and travels alongside the geometry inside snapshots. Conversion happens strictly at export boundaries: `.3mf` and `.step` declare the active unit in file metadata, `.glb` scales vertices by `meters_per_unit()` and converts Z-up to glTF Y-up, and unitless formats (`.stl`, `.obj`) emit raw model coordinates.
