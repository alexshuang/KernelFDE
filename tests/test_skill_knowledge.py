import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_skill_knowledge import INDEX, REFERENCES, check, git


DECODE = f"{REFERENCES}/operators/decode-attention-fwd-optimization/SKILL.md"
DECODE_ROW = "- [`decode_attention_fwd`](operators/decode-attention-fwd-optimization/SKILL.md) · `_fwd`。"
OTHER = f"{REFERENCES}/operators/example-attention-decode-optimization/SKILL.md"
OTHER_ROW = "- [`example.attention.decode`](operators/example-attention-decode-optimization/SKILL.md) · `_fwd`。"
FAMILY = f"{REFERENCES}/families/grouped-decode-optimization/SKILL.md"


class SkillKnowledgeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        git(self.root, "init", "--quiet")
        self.write("README.md", "[优化知识](skills/hcu-triton-optimization/references/index.md)\n")
        self.skill(DECODE, "既有优化经验")
        self.skill(FAMILY, "共用优化经验")
        self.write_index(DECODE_ROW)
        git(self.root, "-c", "core.autocrlf=false", "add", ".")
        git(self.root, "-c", "user.name=Skill Test", "-c", "user.email=skill-test@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "Add initial skill knowledge")
        self.base = git(self.root, "rev-parse", "HEAD").strip()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    def skill(self, path, body):
        name = (self.root / path).parent.name
        self.write(path, f"---\nname: {name}\ndescription: An example skill\n---\n\n# {body}\n")

    def write_index(self, *operator_rows):
        self.write(INDEX, "\n".join((
            "# 索引", "", "## 算子专用技能", "", *operator_rows, "", "## 算子族技能", "",
            "| 算子族 | 适用范围与检索词 | 技能 |", "|---|---|---|",
            "| Grouped decode | `_fwd` | [优化经验](families/grouped-decode-optimization/SKILL.md) |", "",
        )))

    def add_other(self):
        self.skill(OTHER, "另一算子的独立经验")
        self.write_index(DECODE_ROW, OTHER_ROW)

    def test_new_operator_can_share_an_existing_kernel_symbol(self):
        self.add_other()
        self.assertEqual(check(self.root, self.base), [])

    def test_new_operator_requires_a_qualified_unique_id_and_unique_path(self):
        self.add_other()
        self.write_index(DECODE_ROW, OTHER_ROW, OTHER_ROW, OTHER_ROW.replace("example.attention.decode", "short"))
        errors = "\n".join(check(self.root, self.base))
        self.assertIn("duplicate ID 'example.attention.decode'", errors)
        self.assertIn("duplicate skill path", errors)
        self.assertIn("operator ID 'short' must include project, module, and entry", errors)

    def test_new_operator_cannot_edit_existing_documents_or_index_rows(self):
        self.add_other()
        self.skill(DECODE, "错误替换的经验")
        attachment = Path(DECODE).with_name("evidence.md").as_posix()
        self.write(attachment, "# 旧条目中的新增文件\n")
        self.write_index(DECODE_ROW.replace("`_fwd`", "`_other`"), OTHER_ROW)
        errors = "\n".join(check(self.root, self.base))
        self.assertIn("keep the existing index row for 'decode_attention_fwd'", errors)
        self.assertIn(f"{DECODE}: keep existing operator files intact", errors)
        self.assertIn(f"{attachment}: keep existing operator files intact", errors)

    def test_new_operator_cannot_delete_or_move_an_existing_entry(self):
        self.add_other()
        (self.root / DECODE).unlink()
        self.write_index(OTHER_ROW)
        errors = "\n".join(check(self.root, self.base))
        self.assertIn(f"existing operator 'decode_attention_fwd' must keep {DECODE}", errors)
        self.assertIn(f"{DECODE}: keep existing operator files intact", errors)

        moved = DECODE.replace("decode-attention-fwd-optimization", "renamed-decode-optimization")
        self.skill(moved, "移动过的经验")
        self.write_index(DECODE_ROW.replace("decode-attention-fwd-optimization", "renamed-decode-optimization"), OTHER_ROW)
        self.assertIn(f"existing operator 'decode_attention_fwd' must keep {DECODE}",
                      "\n".join(check(self.root, self.base)))

    def test_existing_operator_content_can_be_maintained_in_its_own_change(self):
        self.skill(DECODE, "复测后的经验")
        self.write_index(DECODE_ROW.replace("`_fwd`", "`_fwd`、`_reduction`"))
        self.assertEqual(check(self.root, self.base), [])

    def test_indexed_skill_target_cannot_be_a_directory(self):
        (self.root / DECODE).unlink()
        self.write(f"{DECODE}/notes.md", "# A directory in place of the skill\n")
        self.assertIn(f"{DECODE}: indexed skill must be a regular SKILL.md file", check(self.root))

    def test_git_symlink_mode_is_rejected_even_with_a_regular_working_tree_file(self):
        evidence = Path(DECODE).with_name("evidence.md").as_posix()
        self.write(evidence, "# Example evidence\n")
        for path in (DECODE, FAMILY, evidence, INDEX):
            with self.subTest(path=path):
                # Reproduce the checkout of an index symlink with core.symlinks disabled.
                blob = git(self.root, "hash-object", "-w", path).strip()
                git(self.root, "update-index", "--add", "--cacheinfo", f"120000,{blob},{path}")
                self.assertIn(f"{path}: use a regular path for skill metadata and operator knowledge", check(self.root))

    def test_checks_unindexed_skills_metadata_and_relative_links(self):
        self.skill(OTHER, "未入索引的经验")
        self.write(FAMILY, "---\nname: wrong\ndescription: \"\"\n---\n\n[丢失](missing.md)\n")
        self.write("README.md", "[丢失](unknown.md)\n")
        errors = "\n".join(check(self.root))
        self.assertIn(f"{OTHER}: missing entry", errors)
        self.assertIn(f"{FAMILY}: skill name must be", errors)
        self.assertIn(f"{FAMILY}: expected one nonempty skill description", errors)
        self.assertIn(f"{FAMILY}:6: missing local link target 'missing.md'", errors)
        self.assertIn("README.md:1: missing local link target 'unknown.md'", errors)

    def test_inspects_the_requested_repository_despite_inherited_git_overrides(self):
        with patch.dict(os.environ, {"GIT_DIR": str(self.root / "elsewhere.git"), "GIT_CONFIG_COUNT": "100"}):
            self.assertEqual(check(self.root, self.base), [])

    def test_markup_ignores_code_and_external_links_and_keeps_inline_code_labels(self):
        self.write("README.md", "\n".join((
            "`kernel[grid](..., **config)`",
            "```python", "[示例](missing.py)", "```",
            "~~~~~~~~md", "[示例](missing.md)", "~~~~~~~~",
            "[上游](https://example.com/not-checked)",
            f"[`索引`]({INDEX}#算子专用技能)",
            f"[ref]: {INDEX}",
        )))
        self.assertEqual(check(self.root), [])


if __name__ == "__main__":
    unittest.main()
