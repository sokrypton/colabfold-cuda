"""Unit tests for dev/check_if_constexpr.py."""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "check_if_constexpr.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("check_if_constexpr_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CheckIfConstexprTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_mod()

    def test_builtin_self_test_passes(self):
        self.assertFalse(self.mod.self_test())

    def test_line_comments_continue_across_spliced_newlines(self):
        loop = "for (int i = 0; i < 4; ++i) { f(); }"
        for splice in ("\\\n", "\\\r\n", "\\ \t\n"):
            with self.subTest(splice=splice):
                # The apparent statement is still a comment. The loop is the body.
                live = "if constexpr (A) // note " + splice + "  f();\n" + loop
                self.assertEqual(self.mod.find(live), [3])
                # Both apparent statements belong to one comment.
                hidden = "// example " + splice + "if constexpr (A) " + splice + loop
                self.assertEqual(self.mod.find(hidden), [])

    def test_macro_backslash_continuations_caught(self):
        cases = [
            "#define M() \\\n  if constexpr (A) \\\n    for (int i = 0; i < 4; ++i) { f(); }\n",
            "#define M() \\\r\n  if constexpr (A) \\\r\n    for (int i = 0; i < 4; ++i) { f(); }\r\n",
            "#define M() \\   \n  if constexpr (A) \\  \n    for (int i = 0; i < 4; ++i) { f(); }\n",
            "#define M() \\\n  if constexpr (A) { f(); } \\\n  else \\\n    for (int i = 0; i < 4; ++i) { g(); }\n",
            "#define M() \\\n  if \\\n  constexpr (A) \\\n    while (cond) { f(); }\n",
        ]
        for src in cases:
            with self.subTest(src=src):
                self.assertEqual(len(self.mod.find(src)), 1, src)

    def test_macro_braced_and_stringification_safe(self):
        cases = [
            "#define M() \\\n  if constexpr (A) \\\n    { for (int i = 0; i < 4; ++i) { f(); } }\n",
            "#define M(x) \\\n  if constexpr (A) \\\n    f(#x);\n",
        ]
        for src in cases:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), [], src)

    def test_cpp17_attributes_and_pragma_operator_caught(self):
        cases = [
            "if constexpr (A) [[unlikely]]\n  for (int i = 0; i < 4; ++i) { f(); }\n",
            "if constexpr (A) { f(); } else [[likely]]\n  for (int i = 0; i < 4; ++i) { g(); }\n",
            "if constexpr (A) [[unlikely]] [[maybe_unused]]\n  while (cond) { f(); }\n",
            "if constexpr (A)\n  if (x) [[unlikely]]\n    for (int i = 0; i < 4; ++i) { f(); }\n",
            "if constexpr (A)\n  _Pragma(\"unroll\")\n  for (int i = 0; i < 4; ++i) { f(); }\n",
        ]
        for src in cases:
            with self.subTest(src=src):
                self.assertEqual(len(self.mod.find(src)), 1, src)

    def test_cpp17_attributes_on_safe_bodies(self):
        cases = [
            "if constexpr (A) [[unlikely]] { for (int i = 0; i < 4; ++i) { f(); } }\n",
            "if constexpr (A) [[likely]] f();\n",
        ]
        for src in cases:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), [], src)

    def test_statement_labels_caught_and_scope_resolution_safe(self):
        bad = [
            "if constexpr (A)\nlbl:\n  for (int i = 0; i < 4; ++i) { f(); }\n",
            "if constexpr (A) { f(); } else\nretry:\n  while (cond) { f(); }\n",
            "if constexpr (A) [[unlikely]] l1: l2:\n  do { f(); } while (0);\n",
        ]
        for src in bad:
            with self.subTest(src=src):
                self.assertEqual(len(self.mod.find(src)), 1, src)

        good = [
            "if constexpr (A)\n  std::swap(a, b);\n",
            "if constexpr (A)\nlbl:\n  { for (int i = 0; i < 4; ++i) { f(); } }\n",
            "if constexpr (A)\nlbl:\n  f();\n",
        ]
        for src in good:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), [], src)

    def test_conditional_headers_with_separate_bodies(self):
        loop = "for (;;) { f(); }"
        braced = "{ " + loop + " }"
        for risky in ((), (0,), (1,), (2,), (0, 1, 2)):
            bodies = [loop if i in risky else braced for i in range(3)]
            src = (
                "if constexpr\n"
                "#if defined(FIRST)\n"
                f"  (A) {bodies[0]}\n"
                "#elif defined(SECOND)\n"
                f"  (B) {bodies[1]}\n"
                "#else\n"
                f"  (C) {bodies[2]}\n"
                "#endif\n"
                "#pragma unroll\n"
                "for (;;) g();\n"
            )
            with self.subTest(risky=risky):
                self.assertEqual(self.mod.find(src), [3 + 2 * i for i in risky])

    def test_preprocessor_conditional_branches_caught(self):
        bad = [
            (
                (
                    "if constexpr (A)\n"
                    "#ifdef FOO\n"
                    "  { f(); }\n"
                    "#else\n"
                    "  for (int i = 0; i < 4; ++i) { g(); }\n"
                    "#endif\n"
                ),
                [5],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "#if X == 1\n"
                    "  { f(); }\n"
                    "#elif X == 2\n"
                    "  for (int i = 0; i < 4; ++i) { g(); }\n"
                    "#else\n"
                    "  { h(); }\n"
                    "#endif\n"
                ),
                [5],
            ),
            (
                (
                    "if constexpr (A) { f(); } else\n"
                    "#ifdef FOO\n"
                    "  { g(); }\n"
                    "#else\n"
                    "  for (int i = 0; i < 4; ++i) { h(); }\n"
                    "#endif\n"
                ),
                [5],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "#ifdef FOO\n"
                    "  { f(); }\n"
                    "#else\n"
                    "#  ifdef BAR\n"
                    "  { g(); }\n"
                    "#  else\n"
                    "  for (int i = 0; i < 4; ++i) { h(); }\n"
                    "#  endif\n"
                    "#endif\n"
                ),
                [8],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "#ifdef FOO\n"
                    "  { f(); }\n"
                    "#else\n"
                    "  { g(); }\n"
                    "#endif\n"
                    "else\n"
                    "  for (int i = 0; i < 4; ++i) { h(); }\n"
                ),
                [8],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "#ifdef FOO\n"
                    "  { f(); }\n"
                    "#endif\n"
                    "  for (int i = 0; i < 4; ++i) { g(); }\n"
                ),
                [5],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "  for (int i = 0; i < 4; ++i)\n"
                    "#ifdef FOO\n"
                    "    f();\n"
                    "#else\n"
                    "    { g(); }\n"
                    "#endif\n"
                ),
                [2],
            ),
            (
                (
                    "if constexpr (A)\n"
                    "  do\n"
                    "#ifdef FOO\n"
                    "    g();\n"
                    "#else\n"
                    "    h();\n"
                    "#endif\n"
                    "  while (0);\n"
                    "else\n"
                    "  for (int i = 0; i < 4; ++i) { k(); }\n"
                ),
                [10],
            ),
        ]
        for src, expected in bad:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), expected, src)

    def test_preprocessor_conditional_safe_cases(self):
        good = [
            (
                "if constexpr (A) {\n"
                "#ifdef FOO\n"
                "  f();\n"
                "#else\n"
                "  for (int i = 0; i < 4; ++i) { g(); }\n"
                "#endif\n"
                "}\n"
            ),
            (
                "#ifdef FOO\n"
                "if constexpr (A) { f(); }\n"
                "#elif BAR\n"
                "for (int i = 0; i < 4; ++i) { g(); }\n"
                "#else\n"
                "for (int i = 0; i < 4; ++i) { h(); }\n"
                "#endif\n"
            ),
        ]
        for src in good:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), [], src)

    def test_preprocessor_directive_with_parens_before_header(self):
        bad = [
            (
                "if constexpr\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (A)\n"
                "  for (int i = 0; i < 4; ++i) { f(); }\n",
                [5],
            ),
            (
                "if constexpr\n"
                "#if defined(FOO)\n"
                "  (A)\n"
                "#else\n"
                "  (B)\n"
                "#endif\n"
                "  for (int i = 0; i < 4; ++i) { f(); }\n",
                [7],
            ),
            (
                "if constexpr (A)\n"
                "  for\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (int i = 0; i < 4; ++i) { f(); }\n",
                [2],
            ),
            (
                "if constexpr (A)\n"
                "  while\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (cond) { f(); }\n",
                [2],
            ),
            (
                "if constexpr (A)\n"
                "  switch\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (x) { default: f(); }\n",
                [2],
            ),
            (
                "if constexpr (A)\n"
                "  if\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (x)\n"
                "    for (int i = 0; i < 4; ++i) { f(); }\n",
                [2],
            ),
        ]
        for src, expected in bad:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), expected, src)

        good = [
            (
                "if constexpr\n"
                "#if defined(FOO)\n"
                "#endif\n"
                "  (A) {\n"
                "    for (int i = 0; i < 4; ++i) { f(); }\n"
                "  }\n"
            ),
        ]
        for src in good:
            with self.subTest(src=src):
                self.assertEqual(self.mod.find(src), [], src)


if __name__ == "__main__":
    unittest.main()
