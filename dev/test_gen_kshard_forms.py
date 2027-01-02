"""Pure-CPU regression tests for dev/gen_kshard_forms.py."""
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / 'gen_kshard_forms.py'


def _load_mod():
    spec = importlib.util.spec_from_file_location('gen_kshard_forms_under_test', SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestGenKshardForms(unittest.TestCase):
    def test_declarations_ignores_block_comments(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / 'af3' / 'src'
            src_dir.mkdir(parents=True)
            (src_dir / 'sample.cuh').write_text(
                '/* __global__ void ghostK(__grid_constant__ const FooBar x, int n); */\n'
                '__global__ void realK(__grid_constant__ const FooBar x, /* comment */ int n);\n',
                encoding='utf-8',
            )
            with mock.patch.object(mod, 'ROOT', td):
                marked = mod.declarations()
            self.assertNotIn('ghostK', marked)
            self.assertIn('realK', marked)
            self.assertEqual(marked['realK'], {(2, frozenset({0}))})

    def test_plm_skips_driver_cub_kernels_only_in_its_part_lists(self):
        mod = _load_mod()
        syms = ('void cub::CUB_200700_800_NS::DeviceSegmentedRadixSortKernel<int>(int)\n'
                'void cub::EmptyKernel<void>()\n'
                'void esm2::layerNormK<float>(float*)\n')
        proc = mock.Mock(returncode=0, stdout=syms, stderr='')
        with tempfile.TemporaryDirectory() as td, mock.patch.object(mod, 'ROOT', td), \
             mock.patch.object(mod.kernels, 'kernels', return_value=([('.text._Z3foo', 'sm_80', '')],)), \
             mock.patch.object(mod.subprocess, 'run', return_value=proc), mock.patch.object(sys, 'stdout', io.StringIO()):
            for port in ('plm', 'af3'):
                mod.main([port, '1', 'dummy.o'])
                text = (Path(td) / port / 'src' / 'kshard_forms' / '1.inc').read_text(encoding='utf-8')
                self.assertIn('void esm2::layerNormK<float>(float*);', text)
                self.assertEqual(text.count('void cub::'), 0 if port == 'plm' else 2)

    def test_forms_rejects_unbalanced_templates_malformed_parens_and_empty_args(self):
        mod = _load_mod()
        bad_demangled = [
            'void brokenK<int, float(int)',          # unbalanced '<'
            'void noParenK<int>',                    # missing '('
            'void unclosedParenK<int>(int, float',   # missing ')'
            'void emptyArgK<int>(int, , float)',     # empty parameter
        ]
        for sym in bad_demangled:
            with self.subTest(sym=sym):
                fake_proc = mock.Mock(returncode=0, stdout=sym + '\n', stderr='')
                with mock.patch.object(mod, 'declarations', return_value={'emptyArgK': {(2, frozenset({1}))}}), \
                     mock.patch.object(mod.kernels, 'kernels', return_value=([('.text._Z3foo', 'sm_80', '')],)), \
                     mock.patch.object(mod.subprocess, 'run', return_value=fake_proc):
                    with self.assertRaises(ValueError):
                        mod.forms('dummy.o')

    def test_forms_rejects_unexpected_is_same_v_even_under_python_O(self):
        code = (
            'import importlib.util, sys\n'
            'from unittest import mock\n'
            f'spec = importlib.util.spec_from_file_location("m", {str(SCRIPT_PATH)!r})\n'
            'm = importlib.util.module_from_spec(spec)\n'
            'spec.loader.exec_module(m)\n'
            'sym = "void otherK<int, float, __half, false>(std::enable_if<is_same_v<int, int>>::type*)"\n'
            'proc = mock.Mock(returncode=0, stdout=sym + "\\n", stderr="")\n'
            'with mock.patch.object(m, "declarations", return_value={}), \\\n'
            '     mock.patch.object(m.kernels, "kernels", return_value=([(".text._Z6otherK", "sm_80", "")],)), \\\n'
            '     mock.patch.object(m.subprocess, "run", return_value=proc):\n'
            '    try:\n'
            '        m.forms("dummy.o")\n'
            '    except ValueError:\n'
            '        sys.exit(0)\n'
            '    sys.exit(3)\n'
        )
        r = subprocess.run([sys.executable, '-O', '-c', code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, msg=f'stdout={r.stdout!r} stderr={r.stderr!r}')

    def test_form_a_header_instantiates_stays_out_of_the_list(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / 'af3' / 'src').mkdir(parents=True)
            (Path(td) / 'af3' / 'src' / 'page.cuh').write_text(
                '#if LF_OWN(2) && LF_KSHARD_EXPLICIT && LF_KSHARD_HALF1\n'
                'template __global__ void pageK<true, 3>(const float*, int);\n#endif\n'
                'template __global__ void alwaysK<true>(int);\n')
            mod.ROOT = td
            mod.forms = lambda obj, **_: ['template __global__ void pageK<false, 3>(float const*, int);',
                                     'template __global__ void pageK<true, 3>(float const*, int);']
            with mock.patch('sys.stdout', new_callable=io.StringIO):
                mod.main(['af3', '2', 'unused.o'])
            text = (Path(td) / 'af3' / 'src' / 'kshard_forms' / '2.inc').read_text()
            self.assertIn('pageK<false, 3>', text)
            self.assertNotIn('pageK<true, 3>', text)
            self.assertEqual(mod.made_in_headers(), {'pageK<true,3>'})

    def test_worker_forms_stay_out_of_their_own_list_only(self):
        mod = _load_mod()
        feature = 'template __global__ void featureK<4, false>(int);'
        other = 'template __global__ void otherK<2>(int);'
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'af3' / 'src'
            lists = src / 'kshard_forms'
            lists.mkdir(parents=True)
            (src / 'kshard7_tu.cu').write_text(
                '#if LF_KSHARD_EXPLICIT\n#include "kshard_forms/7.inc"\n'
                '#if LF_FIRST\n#if LF_INNER\n#endif\n#endif\n'
                '#if LF_SECOND\ntemplate __global__ void featureK<4,false>(\n    int);\n#endif\n'
                '#else\n' + other + '\n#endif\n', encoding='utf-8')
            mod.ROOT = td
            mod.forms = lambda obj, **_: [feature, other]
            args = ['af3', '7', 'dummy.o']
            path = lists / '7.inc'
            with mock.patch('sys.stdout', new_callable=io.StringIO):
                mod.main(args)
                text = path.read_text(encoding='utf-8')
                self.assertIn(other, text)
                self.assertNotIn(feature, text)
                with self.assertRaises(SystemExit) as e:
                    mod.main(['--check', *args])
                self.assertEqual(e.exception.code, 0)
                mod.main(['af3', '8', 'dummy.o'])
                self.assertIn(feature, (lists / '8.inc').read_text(encoding='utf-8'))
                # Fail before overwriting a guarded duplicate, even on an object that omits it.
                duplicate = text + '#if LF_SECOND\n' + feature + '\n#endif\n'
                path.write_text(duplicate, encoding='utf-8')
                mod.forms = lambda obj, **_: [other]
                for opts in ([], ['--check']):
                    with self.assertRaisesRegex(SystemExit, r'also instantiated in kshard7_tu\.cu'):
                        mod.main([*opts, *args])
                self.assertEqual(path.read_text(encoding='utf-8'), duplicate)

    def test_forms_under_a_switch_are_kept_and_checked(self):
        mod = _load_mod()
        f = ['template __global__ void k%d<%d>(int);' % (i, i) for i in range(4)]
        head = '// The kernels of kshard2_tu.cu. Written by dev/gen_kshard_forms.py.\n'
        block = '#if LF_SOME_SWITCH   // (note)\n' + f[2] + '\n' + f[3] + '\n#endif\n'
        whole = head + f[0] + '\n' + block + f[1] + '\n'
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'af3' / 'src' / 'kshard_forms' / '2.inc'
            path.parent.mkdir(parents=True)

            def run(made, *cli):
                with mock.patch.object(mod, 'ROOT', td), mock.patch.object(mod, 'forms', return_value=made), \
                     mock.patch.object(sys, 'stdout', io.StringIO()):
                    return mod.main([*cli, 'af3', '2', 'unused.o'])

            for made, differs in ((f[:2], False), (f, False), (f[:3], True), (f[:1], True), (f[1:], True)):
                path.write_text(whole, encoding='utf-8')
                with self.assertRaises(SystemExit) as e:
                    run(made, '--check')
                self.assertEqual(bool(e.exception.code), differs, made)
            for made in (f[:2], f):                      # (the switch off, on: the block stays, and nothing stands twice)
                path.write_text(whole, encoding='utf-8')
                run(made)
                self.assertEqual(path.read_text(encoding='utf-8'), head + f[0] + '\n' + f[1] + '\n' + block)
            run(f[:3])                                   # (half a block: its forms go into the plain list)
            self.assertEqual(path.read_text(encoding='utf-8'), head + ''.join(x + '\n' for x in f[:3]))

    def test_af2_grid_lists_share_one_full_object(self):
        mod = _load_mod()
        grid = ['template __global__ void gridInK<%02d>(int);' % i for i in range(60)]
        shared = ['template __global__ void lnGemmK<1>(int);']
        with tempfile.TemporaryDirectory() as td:
            mod.ROOT = td
            lists = Path(td) / 'af2' / 'src' / 'kshard_forms'
            mod.forms = lambda obj, **_: grid + shared if obj == 'full7' else []
            for n in ('7', '8'):
                mod.main(['af2', n, 'full7'])
                with self.assertRaises(SystemExit) as rc:
                    mod.main(['--check', 'af2', n, 'full7'])
                self.assertEqual(rc.exception.code, 0)
                path = lists / (n + '.inc')
                before = path.read_bytes()
                with self.assertRaisesRegex(SystemExit, 'full kshard7'):
                    mod.main(['af2', n, 'empty8'])
                self.assertEqual(before, path.read_bytes())
            a, b = [(lists / (n + '.inc')).read_text().splitlines()[1:] for n in ('7', '8')]
            self.assertEqual((len(a), len(b)), (32, 29))
            self.assertEqual(sorted(a + b), grid + shared)
            self.assertEqual(b[:2], [grid[3], grid[5]])
            self.assertIn(shared[0], a)

    def test_main_validates_cli_usage(self):
        mod = _load_mod()
        for bad_argv in ([], ['--check'], ['af3', '1'], ['--check', 'af3', '1'], ['af3', '1', 'a.o', 'extra']):
            with self.subTest(bad_argv=bad_argv):
                err = io.StringIO()
                with mock.patch.object(sys, 'stderr', err):
                    with self.assertRaises(SystemExit) as cm:
                        mod.main(bad_argv)
                self.assertEqual(cm.exception.code, 2)

    def test_main_atomic_write_preserves_existing_file_on_failure(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / 'af3' / 'src' / 'kshard_forms'
            out_dir.mkdir(parents=True)
            target = out_dir / '1.inc'
            original = '// original contents\n'
            target.write_text(original, encoding='utf-8')

            with mock.patch.object(mod, 'ROOT', td), \
                 mock.patch.object(mod, 'forms', return_value=['template __global__ void foo<int>(int);']), \
                 mock.patch.object(mod.os, 'replace', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    mod.main(['af3', '1', 'dummy.o'])

            # Original file must be untouched and temporary file cleaned up.
            self.assertEqual(target.read_text(encoding='utf-8'), original)
            leftovers = [p.name for p in out_dir.iterdir() if p.name != '1.inc']
            self.assertEqual(leftovers, [])

            # Successful write atomically updates the file.
            out_buf = io.StringIO()
            with mock.patch.object(mod, 'ROOT', td), \
                 mock.patch.object(mod, 'forms', return_value=['template __global__ void foo<int>(int);']), \
                 mock.patch.object(sys, 'stdout', out_buf):
                mod.main(['af3', '1', 'dummy.o'])
            self.assertEqual(
                target.read_text(encoding='utf-8'),
                '// The kernels of kshard1_tu.cu. Written by dev/gen_kshard_forms.py.\n'
                'template __global__ void foo<int>(int);\n',
            )


if __name__ == '__main__':
    unittest.main()
