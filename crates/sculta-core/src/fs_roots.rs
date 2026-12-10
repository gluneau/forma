//! Opt-in file-access roots shared by the MCP servers (`sculta-mcp`, `sculta-print --mcp`,
//! `sculta-cad --mcp`): `--root DIR` (repeatable) or `SCULTA_MCP_ROOT=DIR[:DIR]`.
//!
//! An empty root list means unrestricted (the default). With roots set, every path is
//! resolved through symlinks (including dangling links) and `..` before it is compared, so
//! neither existing nor newly-created files can escape a root.

use std::path::{Component, Path, PathBuf};

/// Environment variable naming the allowed roots, separated like `PATH`.
pub const ROOT_ENV: &str = "SCULTA_MCP_ROOT";

const MAX_SYMLINK_HOPS: usize = 40;

/// Resolve symlinks (including dangling links) on the path and its ancestors, then collapse
/// `.` and `..` in the part of the path that does not exist yet.
pub fn canonical_path(p: &Path) -> Result<PathBuf, String> {
    let mut abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(p)
    };
    for _ in 0..MAX_SYMLINK_HOPS {
        let mut cur = abs.as_path();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        let next = loop {
            if let Ok(real) = std::fs::canonicalize(cur) {
                let mut out = real;
                for part in tail.iter().rev() {
                    out.push(part);
                }
                return Ok(normalize_lexically(&out));
            }
            if let Ok(meta) = std::fs::symlink_metadata(cur) {
                if meta.file_type().is_symlink() {
                    let target = std::fs::read_link(cur)
                        .map_err(|e| format!("cannot read symlink '{}': {e}", cur.display()))?;
                    let mut next = if target.is_absolute() {
                        target
                    } else {
                        cur.parent().unwrap_or_else(|| Path::new("")).join(target)
                    };
                    for part in tail.iter().rev() {
                        next.push(part);
                    }
                    break normalize_lexically(&next);
                }
            }
            match (cur.parent(), cur.components().next_back()) {
                (Some(parent), Some(Component::Normal(name))) => {
                    tail.push(name.to_os_string());
                    cur = parent;
                }
                (Some(parent), Some(Component::ParentDir)) => {
                    tail.push(std::ffi::OsString::from(".."));
                    cur = parent;
                }
                (Some(parent), Some(Component::CurDir)) => {
                    cur = parent;
                }
                _ => return Ok(normalize_lexically(&abs)),
            }
        };
        abs = next;
    }
    Err(format!(
        "path '{}' exceeds symlink resolution limit",
        p.display()
    ))
}

/// Collapse `.` and `..` that remain in the not-yet-existing tail of a path.
pub fn normalize_lexically(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Collect roots from `--root DIR` / `--root=DIR` arguments (other arguments are skipped)
/// plus the `SCULTA_MCP_ROOT` value, resolved to canonical folders.
///
/// This fails closed: a bare `--root`, a blank value, a blank piece of a non-empty
/// `SCULTA_MCP_ROOT` (`":"`, `"dir:"`, `"a::b"`) or a value that is not an existing folder is
/// an error, never a dropped root. Dropping one used to start the server with no limit at all,
/// or with a limit that looked set but allowed nothing. No `--root` and an unset or empty
/// `SCULTA_MCP_ROOT` give an empty list: unrestricted, as before.
pub fn parse_roots_from<I, S>(args: I, env_root: Option<String>) -> Result<Vec<PathBuf>, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut raw: Vec<String> = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        if s == "--root" {
            match iter.next() {
                Some(val) => raw.push(val.as_ref().to_string()),
                None => return Err("--root needs a folder".into()),
            }
        } else if let Some(rest) = s.strip_prefix("--root=") {
            raw.push(rest.to_string());
        }
    }
    if let Some(env) = env_root.filter(|e| !e.is_empty()) {
        raw.extend(std::env::split_paths(&env).map(|p| p.to_string_lossy().into_owned()));
    }
    raw.iter()
        .map(|s| {
            let dir = s.trim();
            if dir.is_empty() || !Path::new(dir).is_dir() {
                return Err(format!("--root '{dir}' is not a folder"));
            }
            canonical_path(Path::new(dir)).map_err(|e| format!("--root '{dir}' cannot be resolved: {e}"))
        })
        .collect()
}

/// Parse the arguments that follow `--mcp` for `sculta-print` / `sculta-cad`: only
/// `--root DIR` and `--root=DIR` are accepted, so a typo such as `--roots` fails loudly
/// instead of starting an unrestricted server.
pub fn parse_mcp_root_args<S: AsRef<str>>(
    args: &[S],
    env_root: Option<String>,
) -> Result<Vec<PathBuf>, String> {
    let mut i = 0;
    while i < args.len() {
        let s = args[i].as_ref();
        if s == "--root" {
            match args.get(i + 1).map(AsRef::as_ref) {
                Some(v) if !v.trim().is_empty() => i += 2,
                _ => return Err("--root needs a folder".into()),
            }
        } else if let Some(rest) = s.strip_prefix("--root=") {
            if rest.trim().is_empty() {
                return Err("--root needs a folder".into());
            }
            i += 1;
        } else {
            return Err(format!("--mcp only accepts --root DIR (got '{s}')"));
        }
    }
    parse_roots_from(args.iter().map(AsRef::as_ref), env_root)
}

/// Refuse `p` when roots are set and it does not resolve inside one of them.
/// `what` names the path in the error (for example "output path" or "input path").
pub fn check_inside_roots(roots: &[PathBuf], p: &str, what: &str) -> Result<(), String> {
    if roots.is_empty() {
        return Ok(());
    }
    let real = canonical_path(Path::new(p))?;
    if roots.iter().any(|root| real.starts_with(root)) {
        return Ok(());
    }
    let list: Vec<String> = roots.iter().map(|r| r.display().to_string()).collect();
    Err(format!(
        "{what} '{p}' is outside the allowed --root folder(s): {}",
        list.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_root_args_reject_unknown_flags() {
        assert!(parse_mcp_root_args::<&str>(&[], None).unwrap().is_empty());
        assert_eq!(
            parse_mcp_root_args(&["--root", "/tmp"], None)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            parse_mcp_root_args(&["--root=/tmp", "--root", "/"], None)
                .unwrap()
                .len(),
            2
        );
        assert!(parse_mcp_root_args(&["--roots", "/tmp"], None).is_err());
        assert!(parse_mcp_root_args(&["--root"], None).is_err());
        assert!(parse_mcp_root_args(&["--root="], None).is_err());
        assert_eq!(
            parse_mcp_root_args::<&str>(&[], Some("/tmp".into()))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn roots_fail_closed() {
        let dir = std::env::temp_dir();
        let dir = dir.to_str().unwrap();
        let sep = if cfg!(windows) { ";" } else { ":" };
        let missing = std::env::temp_dir().join("sculta-no-such-root-folder");
        let missing = missing.to_str().unwrap();

        // Unset or empty: unrestricted, as before.
        assert!(parse_roots_from::<_, &str>([], None).unwrap().is_empty());
        assert!(parse_roots_from::<_, &str>([], Some(String::new())).unwrap().is_empty());
        assert_eq!(parse_roots_from(["--root", dir], None).unwrap().len(), 1);
        assert_eq!(parse_roots_from::<_, &str>([], Some(dir.into())).unwrap().len(), 1);

        // Every way of naming no folder is an error, never a dropped root.
        for (args, env) in [
            (vec!["--root"], None),
            (vec!["--root", ""], None),
            (vec!["--root", " "], None),
            (vec!["--root="], None),
            (vec!["--root", missing], None),
            (vec!["--root", dir, "--root="], None),
            (vec![], Some(sep.to_string())),
            (vec![], Some(format!("{dir}{sep}"))),
            (vec![], Some(format!("{dir}{sep}{sep}{dir}"))),
            (vec![], Some(missing.to_string())),
        ] {
            assert!(
                parse_roots_from(args.iter(), env.clone()).is_err(),
                "{args:?} env={env:?} must be refused"
            );
            // sculta-print and sculta-cad read the same environment variable.
            if args.is_empty() {
                assert!(parse_mcp_root_args::<&str>(&[], env.clone()).is_err(), "--mcp env={env:?}");
            }
        }
        assert!(parse_mcp_root_args(&["--root", missing], None).is_err());
    }
}
