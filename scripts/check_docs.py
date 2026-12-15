#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

ARCH_REQUIRED_SECTIONS = ("是什么", "与其他架构的关系", "曾经否决的方案", "局限")
BACKEND_REQUIRED_SECTIONS = ("是什么", "适配能力", "未适配", "局限")
COMMIT_TYPES = ("feat", "fix", "docs", "refactor", "test", "perf", "build", "ci", "chore")
BLOCKED_EXTENSIONS = {
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".onnx",
    ".gguf",
    ".sqlite",
    ".sqlite3",
    ".db",
}
MAX_STAGED_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "venv", ".envs", "node_modules", "__pycache__"}

ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
KEY_VALUE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.*)$")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
COMMIT_SUBJECT_RE = re.compile(
    rf"^({'|'.join(COMMIT_TYPES)}): ([a-z0-9][^\r\n]*)$"
)
COMMIT_WITH_SCOPE_RE = re.compile(
    rf"^({'|'.join(COMMIT_TYPES)})\([^)]+\):"
)


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def strip_quotes(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def is_valid_iso_date(value: str) -> bool:
    match = ISO_DATE_RE.match(value)
    if not match:
        return False
    try:
        dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return False
    return True


def normalize_heading_to_slug(heading: str) -> str:
    slug = re.sub(r"[\s_-]+", "-", heading.strip().lower())
    return slug.strip("-")


def parse_frontmatter(lines: list[str]) -> dict | None:
    if not lines or lines[0].strip() != "---":
        return None

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return None

    date_entry: tuple[str, int] | None = None
    code_entries: list[tuple[str, int]] = []
    code_scalar_error: int | None = None
    in_code_list = False

    for i in range(1, end_idx):
        trimmed = lines[i].strip()
        line_no = i + 1
        if not trimmed or trimmed.startswith("#"):
            continue

        if in_code_list:
            if trimmed.startswith("- "):
                item = strip_quotes(trimmed[2:])
                if item:
                    code_entries.append((item, line_no))
                continue
            if KEY_VALUE_RE.match(trimmed):
                in_code_list = False
            else:
                continue

        kv = KEY_VALUE_RE.match(trimmed)
        if not kv:
            continue
        key, rest = kv.group(1), kv.group(2).strip()
        if key == "date":
            date_entry = (strip_quotes(rest), line_no)
        elif key == "code":
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                if inner:
                    for part in inner.split(","):
                        item = strip_quotes(part)
                        if item:
                            code_entries.append((item, line_no))
            elif not rest:
                in_code_list = True
            else:
                code_scalar_error = line_no

    return {
        "date": date_entry,
        "code": code_entries,
        "code_scalar_error": code_scalar_error,
        "body_start": end_idx + 1,
    }


def is_within(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_arch_doc(
    rel_path: Path,
    content: str,
    repo_root: Path,
    required_sections: tuple[str, ...] = ARCH_REQUIRED_SECTIONS,
    expected_slug: str | None = None,
) -> list[str]:
    label = rel_path.as_posix()
    lines = content.lstrip("\ufeff").splitlines()
    errors: list[str] = []

    fm = parse_frontmatter(lines)
    if fm is None:
        errors.append(f"{label}:1: [frontmatter-required] 缺少开头 YAML Frontmatter（需以 --- 包裹并声明 date）。")
        return errors

    date_entry = fm["date"]
    if not date_entry or not date_entry[0]:
        errors.append(f"{label}:1: [meta-date-required] 开头元数据缺少 date 字段；请按 YYYY-MM-DD 格式填写。")
    elif not is_valid_iso_date(date_entry[0]):
        errors.append(f"{label}:{date_entry[1]}: [meta-date-invalid] date \"{date_entry[0]}\" 格式非法；请使用有效日期 YYYY-MM-DD。")

    # Allow empty or omitted `code` before implementation lands; enforce list type when declared.
    if fm["code_scalar_error"] is not None:
        errors.append(
            f"{label}:{fm['code_scalar_error']}: [meta-code-not-list] code 字段必须声明为 YAML 列表（如 `code: [path]` 或多行 `- path`）。"
        )
    for entry_value, line_no in fm["code"]:
        candidate = repo_root / entry_value
        if Path(entry_value).is_absolute() or not is_within(candidate, repo_root):
            errors.append(f"{label}:{line_no}: [meta-code-outside-repo] code 路径 \"{entry_value}\" 超出仓库根目录。")
        elif not candidate.exists():
            errors.append(f"{label}:{line_no}: [meta-code-missing] code 路径 \"{entry_value}\" 在仓库中不存在。")

    sections: dict[str, list[int | bool]] = {}
    first_h1: tuple[str, int] | None = None
    current_section: str | None = None
    in_fence = False

    for i in range(fm["body_start"], len(lines)):
        trimmed = lines[i].strip()
        if trimmed.startswith("```") or trimmed.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        if re.match(r"^#\s+", trimmed):
            if first_h1 is None:
                first_h1 = (re.sub(r"^#\s+", "", trimmed).strip(), i + 1)
            continue

        if re.match(r"^##\s+", trimmed):
            heading = re.sub(r"^##\s+", "", trimmed).strip()
            current_section = heading
            sections.setdefault(heading, [i + 1, False])
            continue

        if current_section and trimmed and not re.match(r"^#{3,6}\s+", trimmed):
            sections[current_section][1] = True

    target_slug = (expected_slug or rel_path.stem).lower()
    if first_h1 is None or not first_h1[0]:
        errors.append(
            f"{label}:{fm['body_start'] + 1}: [title-missing] 缺少一级标题 \"# ...\"；需与标识 \"{target_slug}\" 一致。"
        )
    else:
        actual_slug = normalize_heading_to_slug(first_h1[0])
        if actual_slug != target_slug:
            errors.append(
                f"{label}:{first_h1[1]}: [title-filename-mismatch] 一级标题 \"{first_h1[0]}\" 与标识 \"{target_slug}\" 不一致。"
            )

    for required in required_sections:
        found = sections.get(required)
        if not found:
            errors.append(
                f"{label}:{fm['body_start'] + 1}: [section-missing] 缺少必填章节 \"## {required}\"。"
            )
        elif not found[1]:
            errors.append(
                f"{label}:{found[0]}: [section-empty] 章节 \"## {required}\" 正文为空。"
            )

    return errors


def validate_markdown_links(rel_path: Path, content: str, repo_root: Path) -> list[str]:
    label = rel_path.as_posix()
    lines = content.lstrip("\ufeff").splitlines()
    errors: list[str] = []
    in_fence = False
    base_dir = (repo_root / rel_path).parent

    for idx, line in enumerate(lines, start=1):
        trimmed = line.strip()
        if trimmed.startswith("```") or trimmed.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        sanitized = INLINE_CODE_RE.sub("", line)
        for match in MD_LINK_RE.finditer(sanitized):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith("#"):
                continue
            if raw_target.startswith("<") and raw_target.endswith(">"):
                raw_target = raw_target[1:-1].strip()
            target_part = raw_target.split()[0]
            lowered = target_part.lower()
            if lowered.startswith(("http://", "https://", "mailto:", "file:")):
                continue

            path_only = target_part.split("#", 1)[0]
            if not path_only:
                continue

            resolved = (base_dir / path_only).resolve()
            if not is_within(resolved, repo_root):
                errors.append(f"{label}:{idx}: [link-outside-repo] 相对链接 \"{path_only}\" 超出仓库根目录。")
            elif not resolved.exists():
                errors.append(f"{label}:{idx}: [link-broken] 相对链接 \"{path_only}\" 指向的文件不存在。")

    return errors


def iter_markdown_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*.md")):
        rel = path.relative_to(repo_root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(rel)
    return files


def run_docs_check(repo_root: Path) -> int:
    arch_dir = repo_root / "docs" / "architecture"
    backends_dir = repo_root / "backends"
    if not arch_dir.is_dir():
        print("[docs-check] 失败: 目录 docs/architecture/ 不存在。", file=sys.stderr)
        return 1
    if not backends_dir.is_dir():
        print("[docs-check] 失败: 目录 backends/ 不存在。", file=sys.stderr)
        return 1

    errors: list[str] = []

    arch_files = [
        p.relative_to(repo_root)
        for p in sorted(arch_dir.rglob("*.md"))
        if p.name.lower() != "agents.md"
    ]
    for rel in arch_files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        errors.extend(validate_arch_doc(rel, text, repo_root, ARCH_REQUIRED_SECTIONS))

    backend_readmes = [
        p.relative_to(repo_root)
        for p in sorted(backends_dir.glob("*/README.md"))
    ]
    for rel in backend_readmes:
        text = (repo_root / rel).read_text(encoding="utf-8")
        errors.extend(
            validate_arch_doc(
                rel,
                text,
                repo_root,
                BACKEND_REQUIRED_SECTIONS,
                expected_slug=rel.parent.name,
            )
        )

    md_files = iter_markdown_files(repo_root)
    for rel in md_files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        errors.extend(validate_markdown_links(rel, text, repo_root))

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"[docs-check] 失败: 共发现 {len(errors)} 处文档规范问题。", file=sys.stderr)
        return 1

    print(
        f"[docs-check] 通过: 已校验 {len(arch_files)} 篇架构文档、{len(backend_readmes)} 篇后端 README、{len(md_files)} 份 Markdown 链接。"
    )
    return 0


def run_staged_check(repo_root: Path) -> int:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print("[staged-check] 失败: 无法读取 Git 暂存区。", file=sys.stderr)
        return 1

    entries = [p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p]
    errors: list[str] = []

    for rel_str in entries:
        rel = Path(rel_str)
        name = rel.name
        if (name == ".env" or name.startswith(".env.")) and name != ".env.example":
            errors.append(f"{rel_str}: [blocked-secret] 禁止提交环境密钥文件。")
            continue
        if rel.suffix.lower() in BLOCKED_EXTENSIONS:
            errors.append(f"{rel_str}: [blocked-artifact] 禁止提交模型权重或本地数据库文件。")
            continue

        # Read staged blob size directly from Git index to avoid working-tree skew.
        size_proc = subprocess.run(
            ["git", "cat-file", "-s", f":{rel_str}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if size_proc.returncode == 0 and size_proc.stdout.strip().isdigit():
            size = int(size_proc.stdout.strip())
            if size > MAX_STAGED_BYTES:
                mb = size / (1024 * 1024)
                errors.append(
                    f"{rel_str}: [file-too-large] 暂存对象大小为 {mb:.1f} MiB，超过 5 MiB 上限。"
                )

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"[staged-check] 失败: 共发现 {len(errors)} 项禁止暂存文件。", file=sys.stderr)
        return 1

    print(f"[staged-check] 通过: 已检查 {len(entries)} 个暂存文件。")
    return 0


def validate_commit_message(message: str) -> list[str]:
    subject = ""
    for line in message.lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        subject = stripped
        break

    if not subject:
        return ["[commit-msg-empty] 提交信息主题行为空。"]
    if subject.startswith(("Merge ", 'Revert "')):
        return []

    errors: list[str] = []
    if COMMIT_WITH_SCOPE_RE.match(subject):
        errors.append(
            f"[commit-msg-no-scope] 主题行不应包含 scope，请使用 `<type>: <subject>`：{subject}"
        )
    elif not COMMIT_SUBJECT_RE.match(subject):
        allowed = ", ".join(COMMIT_TYPES)
        errors.append(
            f"[commit-msg-format] 主题行需符合 `<type>: <subject>`（小写开头，允许类型：{allowed}）：{subject}"
        )

    if subject.endswith((".", "。")):
        errors.append(f"[commit-msg-trailing-period] 主题行末尾不加句号：{subject}")

    return errors


def run_commit_msg_check(msg_path: Path) -> int:
    if not msg_path.is_file():
        print(f"[commit-msg] 失败: 找不到提交信息文件 {msg_path}", file=sys.stderr)
        return 1
    errors = validate_commit_message(msg_path.read_text(encoding="utf-8", errors="replace"))
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    return 0


def main() -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description="Language-agnostic repository checks.")
    parser.add_argument("--docs", action="store_true", help="校验架构文档与全仓 Markdown 链接")
    parser.add_argument("--staged", action="store_true", help="检查暂存区敏感文件与大文件")
    parser.add_argument("--commit-msg", type=Path, help="校验指定提交信息文件格式")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.commit_msg is not None:
        return run_commit_msg_check(args.commit_msg)

    run_docs = args.docs or not args.staged
    status = 0
    if run_docs:
        status |= run_docs_check(repo_root)
    if args.staged:
        status |= run_staged_check(repo_root)
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main())
