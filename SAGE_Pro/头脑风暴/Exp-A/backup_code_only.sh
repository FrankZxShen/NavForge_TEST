#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_name="$(basename "$repo_root")"

print_usage() {
  cat <<'USAGE'
用法:
  ./backup_code_only.sh [备份目录]

说明:
  - 默认备份目录为: ./_code_backups
  - 仅打包常见代码/配置文件，自动排除数据、结果、缓存、虚拟环境、.git 等
  - 优先使用 git(如存在)导出；否则使用文件扫描
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

dest_dir="${1:-"$repo_root/_code_backups"}"
mkdir -p "$dest_dir"

stamp="$(date +"%Y%m%d_%H%M%S")"
archive_path="$dest_dir/${repo_name}_code_${stamp}.tar.gz"

tmp_list="$(mktemp)"
cleanup() { rm -f "$tmp_list"; }
trap cleanup EXIT

is_allowed_file() {
  local p="$1"
  case "$p" in
    */.git/*|*/.svn/*|*/.hg/*) return 1 ;;
    */__pycache__/*|*/.pytest_cache/*|*/.mypy_cache/*|*/.ruff_cache/*|*/.cache/*) return 1 ;;
    */.idea/*|*/.vscode/*) return 1 ;;
    */.venv/*|*/venv/*|*/env/*) return 1 ;;
    */node_modules/*|*/dist/*|*/build/*) return 1 ;;
    */data/*|*/datasets/*|*/dataset/*|*/results/*|*/outputs/*|*/output/*|*/runs/*|*/logs/*|*/log/*|*/wandb/*|*/mlruns/*) return 1 ;;
    */checkpoints/*|*/checkpoint/*|*/ckpt/*) return 1 ;;
  esac

  case "$p" in
    *.py|*.pyi|*.sh|*.bash|*.zsh|*.fish|*.ps1) return 0 ;;
    *.c|*.h|*.cc|*.cpp|*.cxx|*.hpp|*.cu) return 0 ;;
    *.go|*.rs|*.java|*.kt|*.scala|*.m|*.mm|*.swift) return 0 ;;
    *.js|*.jsx|*.ts|*.tsx|*.vue|*.svelte) return 0 ;;
    *.rb|*.php|*.lua|*.pl|*.r|*.jl) return 0 ;;
    *.sql|*.proto) return 0 ;;
    *.yaml|*.yml|*.json|*.toml|*.ini|*.cfg|*.conf|*.xml) return 0 ;;
    *.txt) return 0 ;;
    Makefile|makefile|Dockerfile|Dockerfile.*|CMakeLists.txt) return 0 ;;
    requirements*.txt|pyproject.toml|setup.py|setup.cfg|MANIFEST.in|Pipfile|Pipfile.lock|poetry.lock) return 0 ;;
    .gitignore|.gitattributes|.editorconfig|.pre-commit-config.yaml) return 0 ;;
  esac

  return 1
}

write_list_from_git() {
  local git_root
  git_root="$(git -C "$repo_root" rev-parse --show-toplevel 2>/dev/null || true)"
  [[ -n "$git_root" && "$git_root" == "$repo_root" ]] || return 1

  while IFS= read -r -d '' f; do
    if is_allowed_file "$f"; then
      printf '%s\0' "$f" >>"$tmp_list"
    fi
  done < <(git -C "$repo_root" ls-files -z)

  while IFS= read -r -d '' f; do
    if is_allowed_file "$f"; then
      printf '%s\0' "$f" >>"$tmp_list"
    fi
  done < <(git -C "$repo_root" ls-files -z --others --exclude-standard)

  if command -v sort >/dev/null 2>&1; then
    sort -z -u "$tmp_list" -o "$tmp_list" || true
  fi

  [[ -s "$tmp_list" ]] || return 1
  return 0
}

write_list_from_scan() {
  local f rel
  while IFS= read -r -d '' f; do
    rel="${f#"$repo_root"/}"
    if is_allowed_file "$rel"; then
      printf '%s\0' "$rel" >>"$tmp_list"
    fi
  done < <(find "$repo_root" -type f -print0)

  [[ -s "$tmp_list" ]] || return 1
  return 0
}

if command -v git >/dev/null 2>&1 && write_list_from_git; then
  :
else
  write_list_from_scan
fi

tar -C "$repo_root" --transform "s,^,${repo_name}/," --null --files-from "$tmp_list" -czf "$archive_path"

printf '%s\n' "$archive_path"
