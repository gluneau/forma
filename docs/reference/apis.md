# MCP, JS/TS/Edge, and HTTP API reference

Exact interface contracts verified against `wrong-nebula/sculta` `v0.4.6` (`crates/sculta-mcp/src/main.rs`, `bin/sculta-mcp.mjs`, `lib/edge.mjs`, `lib/workerd.mjs`, `lib/index.mjs`, `lib/index.d.ts`, and `crates/sculta-server/src/main.rs`).

## MCP stdio JSON-RPC 2.0 API

- **Executables**: native `sculta-mcp` (`crates/sculta-mcp`) or npm WASM `sculta-mcp` / `sculta mcp` (`bin/sculta-mcp.mjs`).
- **Transport**: newline-delimited JSON-RPC 2.0 over stdin/stdout.
- **Frame limit** (native server): a single request line larger than 16 MiB is rejected with JSON-RPC error `-32600`; the rest of the line is drained and the session stays usable.
- **Protocol version**: `"2024-11-05"`.
- **Server identity**: `{ "name": "sculta-mcp", "version": "0.4.6" }`.
- **Supported methods**: `initialize`, `ping`, `tools/list`, `tools/call`.
- **Token budget**: The contributor ceiling is fewer than 800 `o200k` tokens across all four tool definitions.
- **File-access roots (opt-in)**: start either server with `--root DIR` (repeatable) or `SCULTA_MCP_ROOT=DIR[:DIR]` to confine `eval.out`, `export.path`/`paths`, and `load()`/`import()` files to those folders. Symlinks (including dangling links) are resolved and `..` is collapsed before the check; a request with any path outside the roots is refused whole, before anything is written. Without a root the servers keep their unrestricted behaviour. The native `sculta-mcp`, `sculta-print --mcp` and `sculta-cad --mcp` exit 2 when a root is blank, a `--root` has no folder, or a root is not an existing folder. Recommended whenever an agent can be steered by untrusted content.
- **Same roots for `sculta-print --mcp` and `sculta-cad --mcp`**: both accept the same `--root DIR` / `SCULTA_MCP_ROOT` and apply it to every file a tool reads or writes: `input` files, `out` and `heatmap_out`, and `load()`/`import()` inside scripts. Any argument after `--mcp` other than `--root` is a usage error (exit 2), so a typo cannot start an unrestricted server.

### MCP tools

| Tool | Arguments | Defaults / behavior |
| --- | --- | --- |
| `eval` | `{ code: string, strict?: boolean, out?: string[], part?: string, scene?: boolean, size?: integer, view?: "quad" \| "front" \| "back" \| "right" \| "left" \| "top" \| "iso" }` | `strict` defaults to `true`. Executes `Sculta-Pipe` transactionally with auto-rollback on error or strict invariant failure. Scalar variables persist across calls (and roll back with `tx`); `_`-prefixed mesh vars stay local. Embeds `SPEC_PIPE` in the tool description. `out` exports or renders the listed paths in the same call (`.png` also returns inline). `scene: true` includes all named parts; `size` and `view` apply to fused previews. |
| `inspect` | `{ topic?: "deform" \| "curves" \| "uv" \| "normals" \| "remesh" \| "scene", part?: string, lint?: boolean }` | With no `topic`, `part`, or `lint`, returns compact scene state, invariants, and tags. `part` returns that part's compiled features. `lint: true` runs Layer A craftsmanship checks and the pairwise contact graph. With `topic`, returns the domain specification for that topic. |
| `tx` | `{ action: "checkpoint" \| "rollback" \| "undo" \| "reset", tag?: string }` | `tag` defaults to `"default"`. Mutates or restores O(1) `Arc<PolyMesh>` scene snapshots (including scalar variables and `Scene.unit`). |
| `export` | `{ path?: string, paths?: string[], part?: string, scene?: boolean, size?: integer, view?: "quad" \| "front" \| "back" \| "right" \| "left" \| "top" \| "iso" }` | Writes `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.blend` (via local Blender bridge), or `.png` (`size` defaults to `512`). Provide `path` and/or a non-empty `paths` array; omitting both returns `ERR: missing 'path' or non-empty 'paths'`. Named `view` selects the PNG camera. When `scene: true`, exports or renders all named parts together. |

## JavaScript / TypeScript / Edge WASM API (`sculta`)

Zero runtime dependencies and zero top-level `node:*` imports.

### Package entry points (`package.json` `exports`)

| Import / Condition | Target | Behavior |
| --- | --- | --- |
| `"sculta-3d"` (`workerd`) | `lib/workerd.mjs` | Zero-boilerplate Cloudflare Workers entry; statically imports `../wasm/sculta.wasm`. |
| `"sculta-3d"` (`edge-light`, `fastly`, `browser`) or `"sculta-3d/edge"` | `lib/edge.mjs` | Pure Web-standard loader (zero `node:*` references); accepts `WebAssembly.Module`, `Response`, `Uint8Array`, or URL. |
| `"sculta-3d"` (`node`, `default`) | `lib/index.mjs` | Universal entry with lazy local-file loader for Node.js (`>=18`), Bun, and Deno. |
| `"sculta-3d/sculta.wasm"` / `"sculta-3d/wasm"` | `wasm/sculta.wasm` | Prebuilt `wasm32-unknown-unknown` module (`lib/wasm.d.ts` typed as `WebAssembly.Module`). |

### Top-level functions

| Function | Signature | Return type |
| --- | --- | --- |
| `loadSculta` | `loadSculta(wasmSource?: WasmSource, opts?: LoadScultaOptions)` | `Promise<ScultaEngine>` |
| `evalPipe` | `evalPipe(code: string, opts?: EvalOptions)` | `Promise<ScultaObservation>` |
| `exportMesh` | `exportMesh(code: string, format?: "glb" \| "step" \| "stp" \| "3mf" \| "stl" \| "obj" \| "svg" \| "png", opts?: ExportOptions)` | `Promise<Uint8Array>` |
| `renderPng` | `renderPng(code: string, size?: number, opts?: ExportOptions)` | `Promise<Uint8Array>` |
| `drawSvg` | `drawSvg(code: string, opts?: ExportOptions)` | `Promise<string>` |
| `getSpec` | `getSpec(opts?: SpecOptions)` | `Promise<string>` |
| `getSpecTopic` | `getSpecTopic(topic: string, opts?: TopicOptions)` | `Promise<string>` |

### Exported TypeScript types (`lib/index.d.ts`)

- `WasmSource`: `WebAssembly.Module | WebAssembly.Instance | ScultaEngine | ArrayBuffer | ArrayBufferView | Response | URL | string` (or a `Promise` resolving to any of those).
- `LoadScultaOptions`: `{ fresh?: boolean }` (`fresh: true` creates a new `WebAssembly.Instance` instead of reusing the cached engine).
- `SessionEvalOptions`: `{ dialect?: ScultaDialect; strict?: boolean; unit?: ScultaUnit | string }` (`strict` defaults to `true`, `dialect` defaults to `"pipe"`).
- `EvalOptions extends SessionEvalOptions`: adds `{ wasm?: WasmSource }`.
- `ExportOptions extends EvalOptions`: adds `{ part?: string; size?: number }`.
- `EngineSpecOptions`: `{ dialect?: ScultaDialect; gbnf?: boolean }`; `SpecOptions extends EngineSpecOptions` adds `{ wasm?: WasmSource }`.
- `TopicOptions`: `{ wasm?: WasmSource }`.
- `ScultaObservation`: `{ ok: boolean; elapsed_ms: number; parts: Record<string, ScultaInvariants>; diff: string; warnings: string[]; text: string }`.
- `ScultaInvariants`: `{ verts, edges, faces, tris, watertight, non_manifold_edges, boundary_edges, euler, genus, consistent_winding, degenerate_faces, nan_verts, components, signed_volume, volume, surface_area, bbox_min, bbox_max, size, tags }`.

### `ScultaEngine`, `ScultaSession`, and isolate trap recovery

- `engine.spec(opts?: EngineSpecOptions): string`: returns the compiled language specification or GBNF grammar.
- `engine.specTopic(topic: string): string`: returns the domain specification for `"deform"`, `"curves"`, `"uv"` / `"normals"`, `"remesh"`, or `"scene"`.
- `engine.createSession(): ScultaSession`: allocates a stateful WASM scene session.
- `session.setUnit(unit: ScultaUnit | string): string`: sets the session model unit (`m|cm|mm|um|in|ft`).
- `session.eval(code: string, opts?: SessionEvalOptions): ScultaObservation`: evaluates code against the persistent scene.
- `session.inspect(): ScultaObservation`: returns the current scene observation without mutating state.
- `session.tx(action: "checkpoint" | "rollback" | "undo" | "reset", tag?: string): string`: manages O(1) scene snapshots.
- `session.exportBytes(format, opts?: { part?: string; size?: number }): Uint8Array`: exports a single part or visual render.
- `session.exportSceneBytes(): Uint8Array`: exports all named parts as a multi-node `.glb` scene graph.
- `session.invariants(part?: string): ScultaInvariants`: returns structured invariants for the specified or last-modified part.
- `session.free(): void`: releases the WASM-allocated session handle.
- **Trap recovery:** If any WASM call throws `WebAssembly.RuntimeError` (e.g. out-of-memory), `ScultaEngine` automatically evicts itself from internal caches so subsequent calls instantiate a clean `WebAssembly.Instance`.

## `sculta-server` HTTP/1.1 API (opt-in crate)

Binary built with `cargo build --profile static-release -p sculta-server` (excluded from `default-members`).

### Configuration

| CLI flag | Environment variable | Default | Constraints |
| --- | --- | --- | --- |
| `--bind`, `-b` | `SCULTA_BIND` | `127.0.0.1:8080` (`Dockerfile` sets `0.0.0.0:8080`) | TCP `host:port` bind address. |
| `--workers`, `-w` | `SCULTA_WORKERS` | `available_parallelism().clamp(1, 8)` | Clamped to `1..=64`. |

### Routes

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /health` | None | `200 OK` JSON: `{"status":"ok","version":"0.4.6","workers":N}` |
| `GET /spec` | Optional query `gbnf=1`, `dialect=compact`, or `topic=<name>` | `200 OK` `text/plain; charset=utf-8` |
| `POST /v1/eval` | JSON `{ code, strict?, dialect?, format?, size?, part?, unit?, assets? }` | `format="json"` (default) returns JSON (`ok`, `elapsed_ms`, `text`, `parts`, `diff`, `warnings`); `format="text"` returns `text/plain`; `glb`, `obj`, `stl`, `3mf`, `step`/`stp`, `png`, `svg` return binary + `X-Sculta-*` headers. |
| `POST /v1/process` | JSON `{ asset_base64, input_format?, output_format?, size?, yup?, scale?, center_z0?, decimate?, target_faces?, unit? }` | `scale` accepts a uniform number or `[sx, sy, sz]`; `target_faces` works with or without `decimate`. Returns binary mesh/render (`output_format` defaults to `"glb"`) + `X-Sculta-*` headers. |

### Binary response headers

- `X-Sculta-Exec-Ms`: execution duration in milliseconds.
- `X-Sculta-Watertight`: `true` or `false`.
- `X-Sculta-NonManifold`: integer count of non-manifold edges.
- `X-Sculta-Verts`: integer vertex count.
- `X-Sculta-Faces`: integer face count.

### Hardcoded limits and error status codes

| Limit / guard | Value in `crates/sculta-server/src/main.rs` | HTTP status on violation |
| --- | --- | --- |
| Host filesystem access | `scene.allow_fs_import = false` (assets via base64 only) | `422 Unprocessable Entity` |
| Max statements per request | `scene.max_statements = 1_024` | `422 Unprocessable Entity` |
| Max request body size | `MAX_BODY_BYTES = 16 MiB` (`16 * 1024 * 1024`) | `413 Payload Too Large` |
| Max header line / header count | `16 KiB` per line, `128` lines, `64` unique headers | `431 Request Header Fields Too Large` |
| Chunked request bodies | Rejected (`Content-Length` required) | `501 Not Implemented` |
| Worker queue capacity | `workers * 8` bounded `sync_channel` | `503 Service Unavailable` |
| Socket read/write timeouts | `15` seconds each | Connection closed |
| Worker panic recovery | `std::panic::catch_unwind` | `500 Internal Server Error` |
