//! Bidirectional parametric schema extraction, bounded override evaluation, and variant
//! drift detection for `.sculta` scripts.
//!
//! Inspired by conversational-plus-slider CAD workflows: any top-level scalar assignment in a
//! `.sculta` script becomes a structured parameter spec that a viewer UI or AI agent can adjust
//! without rewriting the script. Optional inline range annotations use standard Sculta-Pipe `#` comments:
//!
//! ```text
//! width = 60.0        # [20..120, step=1] mm: Outer flange width
//! bore_d = 12.0       # [4..30, step=0.5] mm: Center bore diameter
//! holes = 4           # [2..12, step=1] Mounting bolt count
//! ```
//!
//! Plain assignments without annotations (`wall = 3.0`) still extract cleanly with sensible
//! automatic bounds so every numeric parameter is immediately inspectable and overridable.

use crate::{CadError, Result};
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Structured metadata for one top-level scalar parameter in a `.sculta` script.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub label: String,
    pub default: f64,
    pub value: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub line: usize,
    pub drifted: bool,
}

/// Extracted parameter schema for a `.sculta` script.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSchema {
    pub params: Vec<ParamSpec>,
}

/// Result of evaluating a `.sculta` script with parameter overrides.
#[derive(Debug, Clone)]
pub struct ParamEvalResult {
    pub schema: ParamSchema,
    pub rewritten_script: String,
    pub scene: Scene,
}

/// Extract top-level literal numeric parameters from a `.sculta` script.
///
/// Only recognizes top-level assignments of the form `<ident> = <number>` (not expressions
/// referencing other variables, not `_`-prefixed internal helpers, and not `def` bodies).
pub fn extract_params(script: &str) -> ParamSchema {
    let mut params = Vec::new();
    for (idx, raw_line) in script.lines().enumerate() {
        let line_no = idx + 1;
        // Skip indented lines (inside blocks/continuations) or empty/comment lines.
        if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
            continue;
        }
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("def ")
            || trimmed.starts_with("units(")
        {
            continue;
        }

        let (code_part, comment_part) = split_line_comment(trimmed);
        let Some((lhs, rhs)) = code_part.split_once('=') else {
            continue;
        };
        // Reject `==`, `!=`, `<=`, `>=`.
        if rhs.starts_with('=') || lhs.ends_with(['!', '<', '>']) {
            continue;
        }
        let name = lhs.trim();
        if !is_public_param_ident(name) {
            continue;
        }
        let rhs_clean = rhs.trim().trim_end_matches(';').trim();
        let Ok(default) = rhs_clean.parse::<f64>() else {
            continue;
        };
        if !default.is_finite() {
            continue;
        }

        let ann = comment_part.map(parse_comment_annotation).unwrap_or_default();
        let (min, max, step) = match (ann.min, ann.max) {
            (Some(lo), Some(hi)) => (Some(lo), Some(hi), ann.step),
            (lo, hi) => {
                // Provide conservative automatic slider range for unannotated literals.
                let (auto_lo, auto_hi, auto_step) = infer_default_range(default);
                (
                    lo.or(Some(auto_lo)),
                    hi.or(Some(auto_hi)),
                    ann.step.or(Some(auto_step)),
                )
            }
        };

        let label = ann
            .description
            .as_deref()
            .filter(|d| !d.is_empty() && d.len() <= 40)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| humanize_ident(name));

        params.push(ParamSpec {
            name: name.to_string(),
            label,
            default,
            value: default,
            min,
            max,
            step,
            unit: ann.unit,
            description: ann.description,
            line: line_no,
            drifted: false,
        });
    }
    ParamSchema { params }
}

/// Apply parameter overrides to a `.sculta` script, validating declared bounds (if present) and
/// returning the rewritten script plus updated schema with `drifted` flags.
///
/// Unknown parameter names return [`CadError::InvalidOption`]. Out-of-bounds values return
/// [`CadError::InvalidOption`] so callers can preserve the last known good geometry.
pub fn apply_param_overrides(
    script: &str,
    overrides: &BTreeMap<String, f64>,
    enforce_bounds: bool,
) -> Result<(ParamSchema, String)> {
    let mut schema = extract_params(script);
    let mut by_line: BTreeMap<usize, (String, f64)> = BTreeMap::new();

    for (name, &val) in overrides {
        if !val.is_finite() {
            return Err(CadError::InvalidOption(format!(
                "parameter '{name}' must be finite, got {val}"
            )));
        }
        let Some(pos) = schema.params.iter().position(|p| p.name == *name) else {
            let known: Vec<&str> = schema.params.iter().map(|p| p.name.as_str()).collect();
            return Err(CadError::InvalidOption(format!(
                "unknown parameter '{name}' (available: {})",
                if known.is_empty() {
                    "none".to_string()
                } else {
                    known.join(", ")
                }
            )));
        };
        let spec = &mut schema.params[pos];
        if enforce_bounds {
            if let Some(lo) = spec.min {
                if val < lo - 1e-9 {
                    return Err(CadError::InvalidOption(format!(
                        "parameter '{name}' value {val} is below min {lo}"
                    )));
                }
            }
            if let Some(hi) = spec.max {
                if val > hi + 1e-9 {
                    return Err(CadError::InvalidOption(format!(
                        "parameter '{name}' value {val} exceeds max {hi}"
                    )));
                }
            }
        }
        spec.value = val;
        spec.drifted = (val - spec.default).abs() > 1e-9;
        by_line.insert(spec.line, (spec.name.clone(), val));
    }

    let mut out_lines = Vec::new();
    for (idx, raw_line) in script.lines().enumerate() {
        let line_no = idx + 1;
        if let Some((name, val)) = by_line.get(&line_no) {
            let (_, comment) = split_line_comment(raw_line);
            let formatted_val = format_scalar(*val);
            if let Some(c) = comment {
                out_lines.push(format!("{name} = {formatted_val}  # {c}"));
            } else {
                out_lines.push(format!("{name} = {formatted_val}"));
            }
        } else {
            out_lines.push(raw_line.to_string());
        }
    }
    let mut rewritten = out_lines.join("\n");
    if script.ends_with('\n') {
        rewritten.push('\n');
    }
    Ok((schema, rewritten))
}

/// Rewrite a `.sculta` script with parameter overrides and evaluate it into a validated [`Scene`].
pub fn eval_with_params(
    script: &str,
    overrides: &BTreeMap<String, f64>,
    enforce_bounds: bool,
    strict_manifold: bool,
) -> Result<ParamEvalResult> {
    eval_with_params_with_roots(script, overrides, enforce_bounds, strict_manifold, &[])
}

/// Like [`eval_with_params`], but `load()`/`import()` inside the script may only read files
/// under `roots` (empty = unrestricted).
pub fn eval_with_params_with_roots(
    script: &str,
    overrides: &BTreeMap<String, f64>,
    enforce_bounds: bool,
    strict_manifold: bool,
    roots: &[PathBuf],
) -> Result<ParamEvalResult> {
    let (schema, rewritten_script) = apply_param_overrides(script, overrides, enforce_bounds)?;
    let mut scene = Scene::new();
    scene.strict_manifold = strict_manifold;
    scene.set_fs_import_roots(roots.to_vec());
    eval_script(&mut scene, Dialect::Pipe, &rewritten_script).map_err(CadError::Lang)?;
    if scene.part_names().is_empty() {
        return Err(CadError::InvalidGeometry(
            "Sculta-Pipe script produced no parts".into(),
        ));
    }
    Ok(ParamEvalResult {
        schema,
        rewritten_script,
        scene,
    })
}

/// Compare two named parameter sets (e.g. a saved preset vs current values) and return
/// only the parameters that differ.
#[derive(Debug, Clone, Serialize)]
pub struct ParamDelta {
    pub name: String,
    pub baseline: f64,
    pub current: f64,
    pub delta: f64,
}

pub fn diff_params(
    baseline: &ParamSchema,
    overrides: &BTreeMap<String, f64>,
) -> Vec<ParamDelta> {
    let mut out = Vec::new();
    for p in &baseline.params {
        if let Some(&cur) = overrides.get(&p.name) {
            if (cur - p.default).abs() > 1e-9 {
                out.push(ParamDelta {
                    name: p.name.clone(),
                    baseline: p.default,
                    current: cur,
                    delta: cur - p.default,
                });
            }
        }
    }
    out
}

#[derive(Default)]
struct CommentAnnotation {
    min: Option<f64>,
    max: Option<f64>,
    step: Option<f64>,
    unit: Option<String>,
    description: Option<String>,
}

fn parse_comment_annotation(comment: &str) -> CommentAnnotation {
    let mut ann = CommentAnnotation::default();
    let trimmed = comment.trim();
    let rest = if let Some(after_open) = trimmed.strip_prefix('[') {
        if let Some((bracket, tail)) = after_open.split_once(']') {
            for part in bracket.split(',') {
                let p = part.trim();
                if let Some((lo, hi)) = p.split_once("..") {
                    ann.min = lo.trim().parse::<f64>().ok();
                    ann.max = hi.trim().parse::<f64>().ok();
                } else if let Some(step_str) = p.strip_prefix("step=") {
                    ann.step = step_str.trim().parse::<f64>().ok();
                }
            }
            tail.trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    if !rest.is_empty() {
        // Check for optional `<unit>: <description>` prefix like `mm: Outer flange width`.
        if let Some((u, desc)) = rest.split_once(':') {
            let u_clean = u.trim();
            if matches!(
                u_clean,
                "mm" | "cm" | "m" | "in" | "deg" | "rad" | "%" | "count" | "kg" | "N"
            ) {
                ann.unit = Some(u_clean.to_string());
                let d = desc.trim();
                if !d.is_empty() {
                    ann.description = Some(d.to_string());
                }
                return ann;
            }
        }
        ann.description = Some(rest.to_string());
    }
    ann
}

fn split_line_comment(line: &str) -> (&str, Option<&str>) {
    if let Some((code, comment)) = line.split_once('#') {
        (code, Some(comment.trim()))
    } else if let Some((code, comment)) = line.split_once("//") {
        (code, Some(comment.trim()))
    } else {
        (line, None)
    }
}

fn is_public_param_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic()) {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn humanize_ident(ident: &str) -> String {
    let mut out = String::with_capacity(ident.len());
    for (i, part) in ident.split('_').filter(|p| !p.is_empty()).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.extend(chars);
        }
    }
    out
}

fn infer_default_range(v: f64) -> (f64, f64, f64) {
    let is_int = (v - v.round()).abs() < 1e-9;
    if v > 0.0 {
        let lo = if is_int {
            (v * 0.25).floor().max(1.0)
        } else {
            ((v * 0.25) * 10.0).round() / 10.0
        };
        let hi = if is_int {
            (v * 3.0).ceil().max(v + 2.0)
        } else {
            ((v * 3.0) * 10.0).round() / 10.0
        };
        let step = if is_int { 1.0 } else if v >= 10.0 { 0.5 } else { 0.1 };
        (lo, hi, step)
    } else if v < 0.0 {
        let span = v.abs().max(1.0);
        (-span * 3.0, span * 3.0, if is_int { 1.0 } else { 0.5 })
    } else {
        (-10.0, 10.0, 0.5)
    }
}

fn format_scalar(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e12 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
