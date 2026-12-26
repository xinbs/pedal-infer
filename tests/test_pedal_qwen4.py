import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import pedal_qwen4 as config
from tools import bench_qwen4 as bench
from tools import qwen4_quality


class ConfigTest(unittest.TestCase):
    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-decode 1\n")
    def test_decode_requires_ten_tile_profile(self, probe):
        def make(name, **changes):
            dest = self.base / (name + ".json")
            opts = dict(cpu_path=3, cpu_prefetch=1, preset=config.FIXED_TRIAL, cpu_workers=4,
                        four_path="l3-tiles8", vector_path="both", stage_rows=True, pcie_side=True,
                        expert_tiles=10, decode_path=name)
            opts.update(changes)
            config.prepare(self.cfg, self.base / "engine.exe", dest, 18739, None, None, **opts)
            return json.loads(dest.read_bytes())["env"]

        for invalid in (dict(expert_tiles=None), dict(expert_tiles=8), dict(expert_tiles=5),
                        dict(cpu_workers=8), dict(stage_rows=False), dict(vector_path="paired"),
                        dict(decode_path="bad"), dict(bandwidth_path="router"), dict(xs_avx2=True),
                        dict(preset=config.AMPERE_PRESET), dict(lane_trace=True)):
            with self.assertRaises(ValueError):
                make("all", **invalid)
        self.assertFalse(probe.called)
        for name, mask in config.DECODE_PATHS.items():
            env = make(name)
            self.assertEqual(probe.call_args.args[0][-1], "--decode-api")
            self.assertEqual(env["PEDAL_Q4_DECODE"], str(mask))
            self.assertEqual(env["PEDAL_Q4_TILES"], "10")
            for key in ("PEDAL_Q4_BW", "PEDAL_Q4_EARLY_ROWS", "PEDAL_Q4_LANE_TRACE"):
                self.assertNotIn(key, env)
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-lanes 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("old", decode_path="shared")
        self.assertNotIn("PEDAL_Q4_DECODE", make("control", decode_path=None))

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-lanes 1\n")
    def test_expert_tiles_and_diagnostics(self, probe):
        def make(name, **changes):
            dest = self.base / (name + ".json")
            options = dict(cpu_path=3, cpu_prefetch=1, preset=config.FIXED_TRIAL, cpu_workers=4,
                           four_path="l3-tiles8", vector_path="both", stage_rows=True, pcie_side=True,
                           expert_tiles=5)
            options.update(changes)
            config.prepare(self.cfg, self.base / "engine.exe", dest, 18739, None, None, **options)
            return json.loads(dest.read_bytes())["env"]

        for invalid in (dict(expert_tiles=7), dict(cpu_workers=8), dict(four_path="l3-tiles16"),
                        dict(vector_path="packed"), dict(stage_rows=False), dict(pcie_side=False),
                        dict(bandwidth_path="router"), dict(preset=config.AMPERE_PRESET)):
            with self.assertRaises(ValueError):
                make("bad", **invalid)
        self.assertFalse(probe.called)
        for n in (5, 8, 10):
            env = make(str(n), expert_tiles=n)
            self.assertEqual(probe.call_args.args[0][-1], "--lanes-api")
            self.assertEqual(env.get("PEDAL_Q4_TILES", "8"), str(n))
            for k in ("PEDAL_Q4_BW", "PEDAL_Q4_EARLY_ROWS", "PEDAL_Q4_LANE_TRACE"):
                self.assertNotIn(k, env)
        self.assertEqual(make("trace", lane_trace=True)["PEDAL_Q4_LANE_TRACE"], "1")
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-vector 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("old")

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-bandwidth 1\n")
    def test_bandwidth_profile_and_probe(self, probe):
        def make(name, **changes):
            dest = self.base / (name + ".json")
            options = dict(cpu_path=3, cpu_prefetch=1, preset=config.FIXED_TRIAL,
                           cpu_workers=4, four_path="l3-tiles8", vector_path="both",
                           pcie_side=True, stage_rows=True, bandwidth_path=name)
            options.update(changes)
            config.prepare(self.cfg, self.base / "engine.exe", dest, 18739, None, None, **options)
            return json.loads(dest.read_bytes())["env"]

        for invalid in (dict(cpu_workers=8), dict(four_path="tiles8"), dict(stage_rows=False),
                        dict(vector_path=None), dict(pcie_side=False), dict(bandwidth_path="invalid"),
                        dict(preset=config.AMPERE_PRESET)):
            with self.assertRaises(ValueError):
                make("both", **invalid)
        self.assertFalse(probe.called)
        for mode in config.BANDWIDTH_PATHS:
            capability = "router" if mode == "router" else "bandwidth"
            probe.return_value = f"pedal-qwen4 0.1.94\npedal-qwen4-{capability} 1\n"
            env = make(mode)
            self.assertEqual(probe.call_args.args[0][-1], f"--{capability}-api")
            self.assertEqual(env.get("PEDAL_Q4_BW"), {"router": "2", "cpu": "1", "both": "1"}.get(mode))
            self.assertEqual("PEDAL_Q4_EARLY_ROWS" in env, mode in ("gpu", "both"))
            self.assertEqual(env["STRATA_L2_PF"], "0" if mode == "no-l2" else "1")
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-vector 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("old", bandwidth_path="gpu")
        control = make("off", bandwidth_path=None)
        self.assertNotIn("PEDAL_Q4_BW", control)
        self.assertNotIn("PEDAL_Q4_EARLY_ROWS", control)
        self.cfg.setdefault("env", {}).update(PEDAL_Q4_BW="1", PEDAL_Q4_EARLY_ROWS="1")
        with self.assertRaisesRegex(ValueError, "clean Qwen4 source"):
            make("stale", bandwidth_path=None)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-vector 1\n")
    def test_vector_and_staging_paths_only_on_eight_tiles(self, probe):
        def make(name, **changes):
            dest = self.base / (name + ".json")
            opts = dict(cpu_path=3, cpu_prefetch=1, preset=config.FIXED_TRIAL,
                        cpu_workers=4, four_path="l3-tiles8")
            opts.update(changes)
            config.prepare(self.cfg, self.base / "engine.exe", dest, 18739, None, None, **opts)
            return json.loads(dest.read_bytes())["env"]

        for invalid in (dict(cpu_workers=8), dict(four_path="tiles8"), dict(four_path=None),
                        dict(four_path="l3-tiles16"), dict(vector_path="bad"), dict(verify_path="both"),
                        dict(preset=config.AMPERE_PRESET), dict(arena_first=True)):
            with self.assertRaises(ValueError):
                make("bad", stage_rows=True, **invalid)
        self.assertFalse(probe.called)
        for mode, code in config.VECTOR_PATHS.items():
            env = make(mode, vector_path=mode)
            self.assertEqual(probe.call_args.args[0][-1], "--vector-api")
            self.assertEqual(env["PEDAL_Q4_VECTOR"], str(code))
            self.assertNotIn("PEDAL_Q4_STAGE_ROWS", env)
            self.assertNotIn("STRATA_PCIE_SIDE", env)
        env = make("gpu", stage_rows=True, pcie_side=True)
        self.assertNotIn("PEDAL_Q4_VECTOR", env)
        self.assertEqual(env["PEDAL_Q4_STAGE_ROWS"], "1")
        self.assertEqual(env["STRATA_PCIE_SIDE"], "1")
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-four 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("old", vector_path="both")

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-four 1\n")
    def test_four_paths_require_isolated_5900x_profile(self, probe):
        def make(mode, **changes):
            dest = self.base / (mode + ".json")
            opts = dict(cpu_path=3, cpu_prefetch=1, preset=config.FIXED_TRIAL,
                        cpu_workers=4, four_path=mode)
            opts.update(changes)
            cfg = dict(self.cfg, args_written=self.cfg["args"])
            config.prepare(cfg, self.base / "engine.exe", dest, 18739, None, None, **opts)
            return json.loads(dest.read_bytes())

        for changes in (dict(cpu_workers=None), dict(cpu_workers=8), dict(cpu_prefetch=2),
                        dict(cpu_path=2), dict(preset=config.AMPERE_PRESET), dict(verify_path="tail"),
                        dict(arena_first=True), dict(reuse_slots=1), dict(split_blocks=32)):
            with self.assertRaises(ValueError):
                make("l3", **changes)
        self.assertFalse(probe.called)
        for mode, number in config.FOUR_PATHS.items():
            cfg = make(mode)
            self.assertEqual(probe.call_args.args[0][-1], "--four-api")
            self.assertEqual(cfg["args"], cfg["args_written"])
            self.assertEqual(cfg["args"][-4:], ["--pool-workers", "4", "--pool-cores", "14,16,18,20"])
            self.assertEqual(cfg["env"].get("PEDAL_Q4_FOUR"), str(number) if number else None)
            self.assertEqual(cfg["env"]["STRATA_HOST_CORE"], "last")
            self.assertEqual(cfg["qwen4_mtp_min_p"], 0.5)
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-cpu-pf 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("local")

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-cpu-pf 1\n")
    def test_worker_trial_preserves_host_and_pcie(self, probe):
        def make(n, **options):
            dest = self.base / f"workers-{n}.json"
            cfg = dict(self.cfg, args_written=self.cfg["args"])
            params = dict(preset=config.FIXED_TRIAL, cpu_path=3, cpu_prefetch=1, cpu_workers=n)
            params.update(options)
            config.prepare(cfg, self.base / "engine.exe", dest, 18739, None, None, **params)
            return json.loads(dest.read_bytes())

        for opts in (dict(cpu_workers=5), dict(preset=config.MEMORY_TRIAL), dict(verify_path="both")):
            with self.assertRaises(ValueError):
                make(4, **opts)
        self.assertFalse(probe.called)
        for n, cores in ((4, "2,4,6,8"), (8, "2,4,6,8,10,12,14,16")):
            cfg = make(n)
            self.assertEqual(cfg["args"], cfg["args_written"])
            self.assertEqual(cfg["args"][-4:], ["--pool-workers", str(n), "--pool-cores", cores])
            self.assertEqual(cfg["args"][cfg["args"].index("--pcie-frac") + 1], "0.3")
            self.assertEqual(cfg["env"]["STRATA_HOST_CORE"], "last")
        self.assertNotIn("--pool-workers", make(None)["args"])

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-verify 1\n")
    def test_verify_only_on_isolated_cpu_control(self, probe):
        def make(mode, cfg=None, **options):
            params = dict(preset=config.FIXED_TRIAL, cpu_path=3, cpu_prefetch=1, verify_path=mode)
            params.update(options)
            dest = self.base / (mode + ".json")
            config.prepare(cfg or self.cfg, self.base / "engine.exe", dest, 18739, None, None, **params)
            return json.loads(dest.read_bytes())

        for opts in (dict(preset=config.AMPERE_PRESET), dict(cpu_path=1), dict(cpu_prefetch=0),
                     dict(arena_first=True), dict(reuse_slots=1), dict(split_blocks=20)):
            with self.assertRaisesRegex(ValueError, "verify paths"):
                make("both", **opts)
        with self.assertRaisesRegex(ValueError, "verify paths"):
            make("both", dict(self.cfg, args=self.cfg["args"] + ["--pool-workers", "4"]))
        with self.assertRaisesRegex(ValueError, "clean"):
            make("tail", dict(self.cfg, env={"PEDAL_Q4_MERGE": "1"}))
        self.assertFalse(probe.called)
        for mode in ("tail", "merge", "both"):
            cfg = make(mode)
            self.assertEqual(probe.call_args.args[0][-1], "--verify-api")
            self.assertEqual(cfg["env"].get("PEDAL_Q4_MTP_TAIL"), "1" if mode != "merge" else None)
            self.assertEqual(cfg["env"].get("PEDAL_Q4_MERGE"), "1" if mode != "tail" else None)
            self.assertEqual(cfg["qwen4_mtp_min_p"], 0.5)
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-cpu-pf 1\n"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("tail")

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-arena 1\n")
    def test_arena_first_combination_and_isolation(self, probe):
        def make(name, preset=config.FIXED_TRIAL, cfg=None, **options):
            dest = self.base / name
            config.prepare(cfg or self.cfg, self.base / "engine.exe", dest, 18739, None, None,
                           preset=preset, arena_first=True, **options)
            return json.loads(dest.read_bytes())

        for preset in (None, config.AMPERE_PRESET, config.MEMORY_TRIAL):
            with self.assertRaises(ValueError):
                make("invalid.json", preset)
        for flag in ("--ple-io", "--mmap-experts", "--shared-expert-arena"):
            with self.assertRaisesRegex(ValueError, "automatic PLE"):
                make("invalid.json", cfg=dict(self.cfg, args=self.cfg["args"] + [flag, "direct"]))
        with self.assertRaisesRegex(ValueError, "clean"):
            make("invalid.json", cfg=dict(self.cfg, env={"STRATA_IQ3_ARENA_FIRST": "1"}))
        self.assertFalse(probe.called)
        order = make("order.json")
        self.assertEqual(probe.call_args.args[0][-1], "--arena-api")
        self.assertEqual(order["env"]["PEDAL_Q4_ARENA_FIRST"], "1")
        self.assertNotIn("PEDAL_Q4_CPU", order["env"])
        combined = make("all.json", cpu_path=3, cpu_prefetch=1, reuse_slots=1,
                        split_blocks=32, audit_reuse=True)
        self.assertEqual(order["args"], combined["args"])
        self.assertEqual(combined["env"], dict(order["env"], PEDAL_Q4_CPU="3", PEDAL_Q4_CPU_PF="1",
                         PEDAL_Q4_REUSE="1", PEDAL_Q4_REUSE_AUDIT="1", PEDAL_Q4_SPLIT="1",
                         PEDAL_Q4_FETCH_BLOCKS="32"))
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-cpu-pf 1"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("old.json", cpu_path=3, cpu_prefetch=1)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-cpu-pf 1\n")
    def test_cpu_prefetch_requires_matching_path_and_binary(self, probe):
        def make(path, pf):
            config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, None, None,
                           preset=config.FIXED_TRIAL, cpu_path=path, cpu_prefetch=pf)
        for args in ((0, 1), (2, 3)):
            with self.assertRaises(ValueError):
                make(*args)
        self.assertFalse(probe.called)
        make(2, 1)
        self.assertEqual(json.loads(self.out.read_bytes())["env"]["PEDAL_Q4_CPU_PF"], "1")
        self.assertEqual(probe.call_args.args[0][-1], "--cpu-pf-api")
        probe.return_value = "pedal-qwen4 0.1.94\npedal-qwen4-cpu 1"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make(1, 2)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-cpu 1\n")
    def test_cpu_path_is_opt_in_and_fixed_only(self, probe):
        def make(path, preset=config.FIXED_TRIAL, **args):
            config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, None, None,
                           preset=preset, cpu_path=path, **args)
        for preset in (config.MEMORY_TRIAL, config.AMPERE_PRESET, None):
            with self.assertRaises(ValueError):
                make(2, preset)
        for args in (dict(reuse_slots=1), dict(split_blocks=20), dict(xs_avx2=True)):
            with self.assertRaises(ValueError):
                make(3, **args)
        with self.assertRaises(ValueError):
            make(4)
        self.assertFalse(probe.called)
        make(3)
        self.assertEqual(probe.call_args.args[0][-1], "--cpu-api")
        result = json.loads(self.out.read_bytes())
        self.assertEqual(result["env"]["PEDAL_Q4_CPU"], "3")
        self.assertEqual(result["env"]["STRATA_REPEATABLE"], "1")
        self.assertNotIn("PEDAL_Q4_XS_AVX2", result["env"])
        probe.return_value = "pedal-qwen4 0.1.94"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make(1)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-transfer 1\n")
    def test_transfer_needs_supported_binary_layout_and_preset(self, probe):
        def make(name, cfg, preset, reuse, blocks, audit=False):
            path = self.base / name
            config.prepare(cfg, self.base / "engine.exe", path, 18739, None, None,
                           preset=preset, reuse_slots=reuse, split_blocks=blocks, audit_reuse=audit)
            return json.loads(path.read_bytes())

        for preset, slots, blocks in ((None, 1, 20), (config.AMPERE_PRESET, 0, 8),
                                      (config.MEMORY_TRIAL, 7, 0), (config.FIXED_TRIAL, 1, 18)):
            with self.assertRaises(ValueError):
                make("bad.json", self.cfg, preset, slots, blocks)
        with self.assertRaises(ValueError):
            make("bad.json", dict(self.cfg, env={"STRATA_IQ3_SPLIT_FETCH": "1"}),
                 config.FIXED_TRIAL, 1, 20)
        self.assertFalse(probe.called)
        with self.assertRaisesRegex(ValueError, "audit"):
            make("bad.json", self.cfg, config.FIXED_TRIAL, 0, 20, True)
        combined = make("combined.json", self.cfg, config.FIXED_TRIAL, 1, 20, True)
        self.assertEqual(combined["env"]["PEDAL_Q4_REUSE_AUDIT"], "1")
        self.assertEqual(probe.call_args.args[0][-1], "--transfer-api")
        self.assertEqual(combined["env"]["PEDAL_Q4_REUSE"], "1")
        self.assertEqual(combined["env"]["PEDAL_Q4_FETCH_BLOCKS"], "20")
        self.assertEqual(combined["env"]["PEDAL_Q4_SPLIT"], "1")
        only = make("only.json", self.cfg, config.MEMORY_TRIAL, 2, 0)
        self.assertNotIn("PEDAL_Q4_SPLIT", only["env"])
        split = make("split.json", self.cfg, config.MEMORY_TRIAL, 0, 32)
        self.assertNotIn("PEDAL_Q4_REUSE", split["env"])
        probe.return_value = "pedal-qwen4 0.1.94"
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            make("legacy.json", self.cfg, config.MEMORY_TRIAL, 1, 20)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = root = Path(temp.name).resolve()
        (root / "serve").mkdir()
        for name in ("serve/server.py", "dense.bin", "experts.bin", "model.gguf", "profile", "engine.exe",
                     "dense.txt", "experts.txt", "index.txt", "tokenizer.json"):
            (root / name).touch()
        self.meta = root / "native_experts.txt"
        self.meta.write_text("# layout\n" + "".join(f"{i} 23 12 0 1 2 3 4\n" for i in range(40)))
        model = str(root / "model.gguf")
        args = ["--pack", str(root), "--native", model, "--native-dense-gguf", model,
                "--ple-gguf", model, "--expert-profile", str(root / "profile"), "--vram-reserve-mib", "2304"]
        self.cfg = dict(arch="qwen4exp_q4_lite", model_name=config.MODEL, cwd=str(root),
                        args=args, args_written=args.copy(), tokenizer=str(root), qwen4_mtp=str(root),
                        qwen4_mtp_mode="on", qwen4_mtp_spec=3)
        self.out = root / "test.json"

    def prepare(self):
        config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, 3, 0, 1792)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\npedal-qwen4-decode 1\n")
    def test_json_guidance_is_private_and_opt_in(self, probe):
        anchor = "{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}"
        source = "Reasoning effort is set to high.\n" + anchor
        template = self.base / "chat_template.jinja"
        template.write_text(source, encoding="utf-8")
        for name in ("merges.txt", "token_type.json", "vocab.json"):
            (self.base / name).write_bytes(b"fixture")
        for edition in (None, "stable"):
            with self.assertRaisesRegex(ValueError, "experimental"):
                config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739,
                               None, None, edition=edition, json_format=True)
        config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739,
                       None, None, edition="experimental", json_format=True)
        result = json.loads(self.out.read_bytes())
        private = Path(result["tokenizer"])
        self.assertEqual(private, self.out.with_suffix(".tokenizer"))
        self.assertEqual((private / "vocab.json").read_bytes(), b"fixture")
        self.assertEqual(template.read_text(encoding="utf-8"), source)
        modified = (private / "chat_template.jinja").read_text(encoding="utf-8")
        self.assertEqual(modified.count(config.JSON_GUIDANCE), 1)
        self.assertEqual(modified.count(config.RAW_JSON_GUIDANCE), 1)
        with self.assertRaisesRegex(ValueError, "original tokenizer"):
            config.prepare(dict(self.cfg, tokenizer=str(private)), self.base / "engine.exe",
                           self.base / "stable.json", 18739, None, None, edition="stable")
        for invalid in ("unrelated", modified, source + anchor):
            with self.assertRaises(ValueError):
                config.json_format_template(invalid)
        with self.assertRaises(FileExistsError):
            config.create_json_tokenizer(self.base, private)

    def test_format_template_does_not_override_tools_or_messages(self):
        try:
            from jinja2 import Environment, StrictUndefined
        except ImportError:
            self.skipTest("requires the Control runtime's Jinja2")
        original = ("Reasoning effort is set to high."
                    "{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}"
                    "{{ messages|tojson }}")
        template = Environment(undefined=StrictUndefined).from_string(config.json_format_template(original))
        msg = dict(role="user", content="Return a JSON object.")
        for messages, tools in (([msg], [{"name": "write"}]), ([msg, msg], []),
                                ([dict(role="system", content="Return JSON")], []),
                                ([dict(role="user", content="Explain JSON.")], []),
                                ([dict(role="user", content=[])], [])):
            rendered = template.render(messages=messages, tools=tools)
            self.assertNotIn(config.JSON_GUIDANCE, rendered)
        for text, guidance in (("仅输出 JSON 数组", config.RAW_JSON_GUIDANCE),
                               ("Return JSON", config.JSON_GUIDANCE),
                               ("output Json only", config.RAW_JSON_GUIDANCE)):
            user = dict(role="user", content=text)
            rendered = template.render(messages=[user], tools=None)
            self.assertEqual(json.loads(rendered[rendered.index("["):]),
                             [dict(role="system", content=guidance), user])

    @patch("subprocess.check_output")
    def test_editions_match_measured_settings(self, probe):
        versions = {}
        for edition, api in (("stable", "lanes"), ("experimental", "decode")):
            out = self.base / (edition + ".json")
            probe.return_value = f"pedal-qwen4 0.1.94\npedal-qwen4-{api} 1\n"
            config.prepare(self.cfg, self.base / "engine.exe", out, 18739, None, None, edition=edition)
            self.assertEqual(probe.call_args.args[0][-1], f"--{api}-api")
            cfg = json.loads(out.read_bytes())
            cfg.pop("log")
            versions[edition] = cfg
        stable = versions["stable"]
        args = dict(zip(stable["args"][::2], stable["args"][1::2]))
        self.assertEqual((args["--expert-cache"], args["--pool-workers"], args["--pool-cores"]),
                         ("3200", "4", "14,16,18,20"))
        self.assertEqual({k: v for k, v in stable["env"].items() if k.startswith("PEDAL_")}, {
            "PEDAL_Q4_SCHEDULE": "0", "PEDAL_Q4_CPU": "3", "PEDAL_Q4_CPU_PF": "1",
            "PEDAL_Q4_FOUR": "3", "PEDAL_Q4_TILES": "10", "PEDAL_Q4_VECTOR": "3",
            "PEDAL_Q4_STAGE_ROWS": "1"})
        self.assertEqual(stable["env"]["STRATA_PCIE_SIDE"], "1")
        self.assertEqual(versions["experimental"]["env"].pop("PEDAL_Q4_DECODE"), "3")
        self.assertEqual(stable, versions["experimental"])

    def test_editions_reject_other_models_and_overrides(self):
        def generate(source, **options):
            config.prepare(source, self.base / "engine.exe", self.out, 18739, None, None, **options)

        for edition in ("stable", "experimental"):
            for opts in (dict(preset=config.AMPERE_PRESET), dict(bandwidth_path="cpu"), dict(pcie=0),
                         dict(arena_first=True), dict(decode_path="all"), dict(reuse_slots=6),
                         dict(split_blocks=20), dict(lane_trace=True), dict(cpu_workers=8)):
                with self.subTest(edition=edition, opts=opts), self.assertRaises(ValueError):
                    generate(self.cfg, edition=edition, **opts)
            args = self.cfg["args"] + ["--mmap-experts", "1"]
            for changes in (dict(model_name="qwen3.8"), dict(env={"PEDAL_Q4_DECODE": "7"}),
                            dict(args=args, args_written=args), dict(qwen4_mtp_mode="off")):
                with self.assertRaises(ValueError):
                    generate(dict(self.cfg, **changes), edition=edition)
        self.assertFalse(self.out.exists())

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94\n")
    def test_isolation(self, _):
        self.prepare()
        cfg = json.loads(self.out.read_bytes())
        self.assertEqual(cfg["env"]["PEDAL_Q4_SCHEDULE"], "3")
        self.assertEqual(cfg["host"], "127.0.0.1")
        for key in ("args", "args_written"):
            self.assertEqual(self.cfg[key][-1], "2304")
            self.assertEqual(cfg[key][-1], "1792")
        with self.assertRaises(FileExistsError):
            self.prepare()

    @patch("subprocess.check_output", return_value="strata 0.1.94")
    def test_wrong_engine(self, _):
        with self.assertRaisesRegex(ValueError, "unexpected engine"):
            self.prepare()

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94")
    def test_fixed_split(self, _):
        config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, 0, 2048,
                       slots=2304, pcie=0.3, no_lookup=True)
        result = json.loads(self.out.read_bytes())
        self.assertEqual(result["env"]["PEDAL_Q4_SCHEDULE"], "0")
        self.assertEqual(result["env"]["STRATA_LOOKUP_MAX_T"], "0")
        for key in ("args", "args_written"):
            self.assertEqual(result[key][-4:], ["--expert-cache", "2304", "--pcie-frac", "0.3"])

    def test_window_metadata_cannot_hide_an_engine_override(self):
        config.validate(dict(self.cfg, args=self.cfg["args"] + ["--spec", "3"]))
        for key in ("args", "args_written", "user_args"):
            for extra in (["--spec", "4"], ["--spec=4"], ["--spec"], ["--mtp-max-t", "3"],
                          ["--spec", "3", "--spec", "4"]):
                with self.subTest(key=key, extra=extra), self.assertRaisesRegex(ValueError, "Qwen4"):
                    config.validate(dict(self.cfg, **{key: self.cfg.get(key, []) + extra}))

    def test_wrong_weights(self):
        for delta in (dict(arch="flash"), dict(qwen4_mtp_spec=2), dict(args=[])):
            with self.assertRaises(ValueError):
                config.validate(dict(self.cfg, **delta))
        self.meta.write_text(self.meta.read_text().replace("23 12", "20 12", 1))
        with self.assertRaisesRegex(ValueError, "40 IQ4"):
            config.validate(self.cfg)
        self.meta.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            config.validate(self.cfg)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94")
    def test_ampere_profile_is_opt_in(self, _):
        before = json.dumps(self.cfg)
        config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, None, None,
                       preset=config.AMPERE_PRESET)
        result = json.loads(self.out.read_bytes())
        self.assertEqual(json.dumps(self.cfg), before)
        self.assertEqual(result["pedal_profile"], "qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x")
        self.assertEqual(result["env"]["PEDAL_Q4_SCHEDULE"], "0")
        self.assertEqual(result["env"]["STRATA_LOOKUP_MAX_T"], "0")
        self.assertNotIn("STRATA_IQ3_REUSE_SLOTS", result["env"])
        self.assertEqual(result["args_written"], result["args"])
        for flag, value in (("--spec", "3"), ("--expert-cache", "2688"), ("--pcie-frac", "0.3")):
            self.assertEqual(result["args"].count(flag), 1)
            self.assertEqual(result["args"][result["args"].index(flag) + 1], value)

    def test_reject_foreign_profile_and_overrides(self):
        for delta in (dict(model_name="qwen3.8-flash-next-iq3_s"),
                      dict(model_name="qwen4-35b-a3b-ud-q4_k_xl"),
                      dict(pedal_profile="qwen3.8-flash-next-iq3_s"),
                      dict(env={"STRATA_IQ3_REUSE_SLOTS": "6"}),
                      dict(args_written=["--spec", "4"]), dict(user_args=["--spec", "4"])):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                config.prepare(dict(self.cfg, **delta), self.base / "engine.exe", self.out,
                               18739, None, None, preset=config.AMPERE_PRESET)
        with self.assertRaisesRegex(ValueError, "manual tuning"):
            config.prepare(self.cfg, self.base / "engine.exe", self.out, 18739, None, None,
                           slots=2304, preset=config.AMPERE_PRESET)
        self.assertFalse(self.out.exists())

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94")
    def test_memory_trial_is_separate_and_preserves_model_options(self, _):
        def generate(source, path, **opts):
            config.prepare(source, self.base / "engine.exe", path, 18739, None, None, **opts)
            return json.loads(path.read_bytes())

        normal = generate(self.cfg, self.out, preset=config.AMPERE_PRESET)
        trial = generate(self.cfg, self.base / "trial.json", preset=config.MEMORY_TRIAL)
        self.assertEqual(trial["env"], dict(normal["env"], **config.MEMORY_ENV))
        self.assertFalse(config.MEMORY_ENV.keys() & normal["env"].keys())
        for field in ("args", "args_written"):
            args = normal[field].copy()
            args[args.index("--expert-cache") + 1] = "3200"
            args[args.index("--vram-reserve-mib") + 1] = "1536"
            self.assertEqual(trial[field], args)
        for key in ("qwen4_mtp_min_p", "qwen4_mtp_spec", "model_name", "exe"):
            self.assertEqual(normal[key], trial[key])
        fixed = generate(self.cfg, self.base / "fixed.json", preset=config.FIXED_TRIAL)
        self.assertEqual(fixed["args"], trial["args"])
        self.assertEqual(fixed["env"], dict(trial["env"], STRATA_REPEATABLE="1",
                                            STRATA_ADAPT_LAG="0", STRATA_ADAPT_ASYNC="0"))
        with self.assertRaises(ValueError):
            generate(fixed, self.base / "mixed.json", preset=config.MEMORY_TRIAL)
        for options in ({}, {"preset": config.AMPERE_PRESET},
                        {"preset": config.MEMORY_TRIAL, "xs_avx2": True}):
            with self.assertRaises(ValueError):
                generate(trial, self.base / "invalid.json", **options)

    @patch("subprocess.check_output", return_value="pedal-qwen4 0.1.94")
    def test_xs_requires_explicit_opt_in(self, _):
        args = (self.base / "engine.exe", self.out, 18739, None, None)
        with self.assertRaisesRegex(ValueError, "matching Qwen4"):
            config.prepare(self.cfg, *args, xs_avx2=True)
        config.prepare(self.cfg, *args, preset=config.AMPERE_PRESET, xs_avx2=True)
        experimental = json.loads(self.out.read_bytes())
        self.assertEqual(experimental["env"]["PEDAL_Q4_XS_AVX2"], "1")
        normal = self.base / "normal.json"
        config.prepare(experimental, args[0], normal, 18739, None, None, preset=config.AMPERE_PRESET)
        self.assertNotIn("PEDAL_Q4_XS_AVX2", json.loads(normal.read_bytes())["env"])


class TimingTest(unittest.TestCase):
    def test_lane_metrics_exclude_warmup_and_quality(self):
        def snap(n, lanes=5):
            return "".join(
                f"pedal-qwen4: lane={i} batches={n*4096} gu={n*64} down={n*256} "
                f"ticks={n*1000} wait={n*50} first=0,0,0,0,0,0,0,0,{n}\n" for i in range(lanes))

        marker = "strata decode timing: "
        log = marker.join((snap(1), snap(2), snap(3) + snap(4, 4), snap(5)))
        trace = bench.lane_metrics(log, 3)
        self.assertEqual((trace["start_batch"], trace["end_batch"]), (8192, 12288))
        self.assertEqual(trace["wait_pct"], 5)
        self.assertEqual(trace["share_span_pct_points"], 0)
        self.assertEqual(trace["lanes"][4]["weight_bytes"], 1703936 // 8)
        self.assertEqual(trace["lanes"][0]["share_pct"], 20)
        self.assertIsNone(bench.lane_metrics("control", 3))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            bench.lane_metrics(log, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench.lane_metrics(marker + snap(1) * 2, 2)

    def test_arena_first_metrics_validate_real_allocation_and_table(self):
        a = "pedal-qwen4: PLE lock deferred rows=160003584 bytes=11520258048 format=IQ4_NL\n"
        b = "strata generate: expert arena: cudaHostRegister PORTABLE ok; large pages (2097152 B, 32 pieces)\n"
        c = "pedal-qwen4: PLE table locked in RAM after arena rows=160003584 bytes=11520258048 format=IQ4_NL seconds=11.376\n"
        self.assertEqual(bench.arena_metrics(b), {})
        info = bench.arena_metrics(a+b+c)
        self.assertTrue(info["arena_first"])
        self.assertEqual(info["ple_lock_seconds"], 11.376)
        for bad in (a+b, b+c, b+a+c, a+c+b, a+b+c+c, a+b.replace("2097152", "4096")+c,
                    a+b+c.replace("IQ4_NL", "Q8"), a+b+c.replace("160003584", "160003585"),
                    a+b+c+"PLE table lock given back"):
            with self.assertRaisesRegex(ValueError, "arena order"):
                bench.arena_metrics(bad)

    def test_transfer_stats_require_readback_and_exclude_untimed_requests(self):
        mark = "pedal-qwen4: reuse active slots=1\npedal-qwen4: reuse checked=1 bytes=1703936\n"
        stamp = "pedal-qwen4: split T=2 bytes=1703936 cut=1114112 blocks=20\n"
        stats = "pedal-qwen4: reuse demand=2 hits=1 filled=1 bypass=0 full=0 bytes=3407872 saved=1703936\n"
        log = mark + stamp + stats * 15
        data = bench.transfer_metrics(log, 15, 9)
        self.assertEqual(data["reused_bytes"], 8 * 1703936)
        self.assertEqual(data["reused_pct"], 50)
        self.assertEqual((data["planned_groups"], data["reused_groups"]), (16, 8))
        self.assertEqual((data["reuse_readbacks"], data["reuse_filled_requests"]), (1, 15))
        with self.assertRaises(ValueError):
            bench.transfer_metrics(log + "pedal-qwen4: reuse checked=1 bytes=1703936\n" * 15, 15, 9)
        self.assertEqual(data["split_windows"], [2])
        for bad in (log.replace("checked=1", "checked=0"), log.replace("hits=1", "hits=0"), log + stats):
            with self.assertRaises(ValueError):
                bench.transfer_metrics(bad, 15, 9)

    @patch("builtins.print")
    @patch("requests.Session")
    @patch.object(bench, "request")
    def test_quality_artifacts_include_warmup_and_extra_but_not_in_tps(self, ask, session, _):
        session.return_value.__enter__.return_value.get.return_value.json.return_value = {
            "data": [{"id": config.MODEL}]}
        ask.return_value = dict(answer="private answer", reasoning="private thought", finish_reason="stop",
                                first_token_s=0.05, first_answer_s=0.1, elapsed_s=0.2,
                                timings=dict(predicted_n=10, predicted_ms=100))
        with tempfile.TemporaryDirectory() as temp:
            cfg = Path(temp) / "server.json"
            cfg.write_text(json.dumps(dict(port=18739)))
            out = Path(temp) / "data.json"
            self.assertEqual(len(bench.measure(cfg, out, True)), 8)
            hashes = out.with_suffix(".hashes.json")
            self.assertEqual(len(json.loads(hashes.read_bytes())), 15)
            self.assertEqual(len(json.loads(out.with_suffix(".quality.json").read_bytes())), 6)
            self.assertNotIn(b"private", hashes.read_bytes() + out.read_bytes())
            self.assertEqual(ask.call_count, 15)
            out.unlink()
            with self.assertRaises(FileExistsError):
                bench.measure(cfg, out, True)
            self.assertFalse(out.exists())

    def test_digest_detects_answer_changes_without_retaining_text(self):
        response = dict(answer="甲", reasoning="", finish_reason="stop", timings={"predicted_n": 2})
        digest = bench.response_digest(response)
        self.assertEqual(digest["answer"], hashlib.sha256("甲".encode()).hexdigest())
        self.assertNotIn("甲", str(digest))
        for change in (dict(answer="乙"), dict(reasoning="x"), dict(finish_reason="length"),
                       dict(timings={"predicted_n": 3})):
            self.assertNotEqual(digest, bench.response_digest(dict(response, **change)))

    def test_engine_counters_exclude_warmup_and_weight_windows(self):
        start = "test engine started: pedal.exe --serve\n"
        def record(n, windows, wait, hits):
            return (f"decode timing: {windows} windows, verify (GPU-reach wait {wait} + host [plan 1 CPU 2.50])\n"
                    f"strata serve: prompt 2 tokens, {n} generated in 40 ms\n"
                    f"decode expert cache hit rate: x ({hits} hits / 90 lookups); "
                    "10 more read by the GPU (10% of all 100 routed)\n")
        log = start + record(128, 10, 8, 5) + record(10, 1, 1, 80) + record(20, 3, 3, 70)
        rows = [dict(launch_id=hashlib.sha256(start.encode()).hexdigest(), predicted_n=n,
                     run=i, predicted_ms=60) for i, n in enumerate((10, 20), 1)]
        data = bench.engine_metrics(rows, log)
        phases = log.replace("verify (", "verify 11.5 (").replace("2.50])", "2.50]) + draft 2.0 + other 0")
        phases = phases.replace("40 ms", "40 ms, drafts accepted 3 of 4")
        phases = phases.replace("draft 2.0", "draft 9.0", 1).replace("draft 2.0", "draft 1.0", 1)
        phases += "pedal-qwen4: greedy MTP tail enabled\npedal-qwen4: mapped verify T=3\n"
        phases += ("4 pool workers on logical processors 2,4,6,8, the host thread on 22 (draining too)\n"
                   "CpuMoeMissPool: active (workers=5, pcie_frac=0.30, calib=off)\n")
        detail = bench.engine_metrics(rows, phases)
        self.assertEqual((detail["pool_workers"], detail["host_core"]), (4, 22))
        self.assertEqual(detail["pool_cores"], [2, 4, 6, 8])
        self.assertEqual(detail["fixed_pcie_frac"], 0.30)
        self.assertEqual([r["cpu_pct_all_routes"] for r in detail["rounds"]], [10, 20])
        tiled = phases.replace("2,4,6,8", "14,16,18,20") + (
            "pedal-qwen4: four workers mode=7 tiles=16\npedal-qwen4: five-slice L3 prefetch active\n")
        actual = bench.engine_metrics(rows, tiled)
        self.assertEqual((actual["four_mode"], actual["tiles_per_expert"], actual["five_slice_l3"]),
                         (7, 16, True))
        fast = tiled.replace("mode=7 tiles=16", "mode=3 tiles=8").replace("mapped verify", "staged rows")
        fast += ("pedal-qwen4: paired Q4_K active\npedal-qwen4: packed IQ4_XS active\n"
                 "pedal-qwen4: staged rows T=2\n")
        detail_fast = bench.engine_metrics(rows, fast)
        self.assertEqual(detail_fast["staged_windows"], [2, 3])
        self.assertFalse(detail_fast["bandwidth_prefetch"])
        self.assertEqual(detail_fast["early_rows_windows"], [])
        overlap = fast + "pedal-qwen4: overlapped rows T=3\npedal-qwen4: cancellable L3 hints active\n"
        detail_overlap = bench.engine_metrics(rows, overlap)
        self.assertTrue(detail_overlap["bandwidth_prefetch"])
        router = bench.engine_metrics(rows, fast + "pedal-qwen4: cancellable router active\n")
        self.assertTrue(router["cancellable_router"])
        self.assertFalse(router["bandwidth_prefetch"])
        self.assertEqual(detail_overlap["early_rows_windows"], [3])
        for broken in (overlap.replace("overlapped rows T=3", "overlapped rows T=5"),
                       overlap.replace("packed IQ4_XS", "other")):
            with self.assertRaisesRegex(ValueError, "bandwidth path"):
                bench.engine_metrics(rows, broken)
        self.assertTrue(detail_fast["paired_q4_k"] and detail_fast["packed_iq4_xs"])
        decode = fast.replace("tiles=8", "tiles=10").replace("paired Q4_K", "aligned Q4_K")
        decode = decode.replace("packed IQ4_XS active", "IQ4_XS decode nt=1")
        decode += "pedal-qwen4: IQ4_XS decode nt=2\n"
        observed = bench.engine_metrics(rows, decode)
        self.assertTrue(observed["aligned_q4_k"])
        self.assertEqual(observed["decoded_token_counts"], [1, 2])
        for broken in (decode.replace("nt=2", "nt=6"), decode.replace("tiles=10", "tiles=5"),
                       decode + "pedal-qwen4: paired Q4_K active\n"):
            with self.assertRaisesRegex(ValueError, "decode path"):
                bench.engine_metrics(rows, broken)
        for broken in (fast.replace("T=2", "T=8"), fast.replace("mode=3", "mode=1"),
                       fast + "pedal-qwen4: mapped verify T=2\n"):
            with self.assertRaisesRegex(ValueError, "vector or staging"):
                bench.engine_metrics(rows, broken)
        for field in ("tiles=16", "14,16,18,20", "five-slice L3"):
            with self.assertRaisesRegex(ValueError, "four-worker"):
                bench.engine_metrics(rows, tiled.replace(field, "broken"))
        self.assertIsNone(data["pool_workers"])
        with self.assertRaisesRegex(ValueError, "invalid draft counters"):
            bench.engine_metrics(rows, phases.replace("3 of 4", "5 of 4"))
        self.assertEqual(detail["draft_ms_per_window"], 1.75)
        self.assertEqual(detail["rounds"][0]["verify_ms_per_window"], 11.5)
        self.assertEqual((detail["drafts_accepted"], detail["drafts_proposed"]), (6, 8))
        self.assertEqual(detail["merge_windows"], [3])
        self.assertTrue(detail["mtp_tail"])
        for broken in ("drafts accepted", "+ draft"):
            with self.assertRaisesRegex(ValueError, "incomplete verify"):
                bench.engine_metrics(rows, phases.replace(broken, "missing", 1))
        self.assertEqual([r["windows"] for r in data["rounds"]], [1, 3])
        self.assertEqual(data["rounds"][1]["decode_ms_per_window"], 20)
        self.assertAlmostEqual(data["rounds"][1]["tokens_per_window"], 20 / 3)
        self.assertEqual(data["rounds"][0]["gpu_wait_ms_per_window"], 1)
        detailed = log.replace("2.50])", "2.50]) per layer-window: CPU experts 2.00 (2.10 entries)")
        self.assertEqual(bench.engine_metrics(rows, detailed)["rounds"][1]["approx_cpu_us_per_expert"], 31.25)
        with self.assertRaises(ValueError):
            bench.engine_metrics(rows, detailed.replace("CPU experts", "missing", 1))
        self.assertEqual(data["windows"], 4)
        self.assertEqual(data["gpu_wait_ms_per_window"], 2.5)
        self.assertAlmostEqual(data["cache_hit_pct"], 100 * 150 / 180)
        self.assertEqual(data["resident_pct_all_routes"], 75)
        self.assertEqual(data["cpu_pct_all_routes"], 15)
        for invalid in (start + log, log.replace("20 generated", "30 generated"), log.replace("3 windows", "0 windows"),
                        log.replace("90 lookups", "89 lookups"), log.replace("decode timing:", "")):
            with self.assertRaises(ValueError):
                bench.engine_metrics(rows, invalid)

    def test_additional_answers_require_format_value_and_stop(self):
        def score(finish, transform):
            answers = iter(transform(json.dumps(v)) for _, _, v in qwen4_quality.CASES)
            def request(*_):
                return dict(finish_reason=finish, answer=next(answers))
            return qwen4_quality.check(None, None, None, request)
        self.assertTrue(all(score("stop", str).values()))
        self.assertFalse(any(score("length", str).values()))
        self.assertFalse(any(score("stop", lambda x: "```json\n" + x + "\n```").values()))
        self.assertFalse(any(score("stop", lambda _: "0").values()))

    def test_stability_requires_distinct_launches_and_same_settings(self):
        groups = [[dict(run=i, task=name, high=high, ttft=0.1, predicted_n=151, launch_id=tag,
                        settings_id="fixed", predicted_ms=1000, answer_chars=1, reason_chars=int(high),
                        finish="stop", score={"sql": "3/3", "json": "5/5"}.get(name))
                   for i in (1, 2) for name, _, high, _ in bench.TASKS[1:]]
                  for tag in ("one", "two", "three")]
        self.assertTrue(bench.stability(groups)["all_starts_over_150"])
        slower = [[dict(row) for row in group] for group in groups]
        slower[0][-1]["predicted_ms"] = 2000
        result = bench.stability(slower)
        self.assertEqual(result["first_round_tps"], 151)
        self.assertAlmostEqual(result["second_round_tps"], 151 * 12 / 13)
        self.assertAlmostEqual(result["second_round_change_pct"], -100 / 13)
        faster = [[dict(row, predicted_n=161) for row in group] for group in groups]
        self.assertTrue(bench.stability(faster)["all_rounds_over_160"])
        faster[0][0]["predicted_n"] = 157
        report = bench.stability(faster)
        self.assertTrue(report["all_starts_over_160"])
        self.assertFalse(report["all_rounds_over_160"])
        peak = [[dict(row, predicted_n=181) for row in group] for group in groups]
        self.assertTrue(bench.stability(peak)["all_rounds_over_180"])
        peak[1][0]["predicted_n"] = 177
        self.assertFalse(bench.stability(peak)["all_rounds_over_180"])
        with self.assertRaises(ValueError):
            bench.stability([groups[0], groups[0], groups[1]])
        groups[2][0]["predicted_n"] = 143
        report = bench.stability(groups)
        self.assertGreater(report["tps"], 150)
        self.assertEqual(report["start_range_tps"], 1)
        self.assertEqual(report["round_range_tps"], [2, 0])
        self.assertAlmostEqual(report["start_stddev_tps"], 2 ** .5 / 3)
        self.assertEqual(report["min_round_tps"], 149)
        self.assertFalse(report["all_starts_over_150"])
        groups[2][0]["settings_id"] = "other"
        with self.assertRaisesRegex(ValueError, "settings"):
            bench.stability(groups)

    def test_engine_log_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "engine.log"
            cfg = dict(exe="pedal.exe", log=str(log), port=18739)
            log.write_text("[strata] 12:00:00 engine started: pedal.exe --serve\n")
            old = bench.launch_info(cfg)
            self.assertEqual(bench.launch_info(dict(cfg, exe="other.exe")), {})
            log.write_text("[strata] 12:01:00 engine started: pedal.exe --serve\n")
            new = bench.launch_info(dict(cfg, port=18740))
            self.assertEqual(new["settings_id"], old["settings_id"])
            self.assertNotEqual(new["launch_id"], old["launch_id"])

    def test_weighting_and_validation(self):
        rows = [dict(run=i, task=name, high=high, ttft=0.1, predicted_n=100,
                     predicted_ms=500 if high else 1500, answer_chars=1, reason_chars=int(high),
                     finish="stop", score={"sql": "3/3", "json": "5/5"}.get(name))
                for i in (1, 2) for name, _, high, _ in bench.TASKS[1:]]
        self.assertEqual(bench.summarize(rows)["tps"], 100)
        with self.assertRaises(ValueError):
            bench.summarize(rows[:-1])
        for change in (dict(predicted_n=2049), dict(score="4/5"), dict(finish="length"),
                       dict(predicted_ms=0), dict(answer_chars=0), dict(task="zh")):
            with self.assertRaises(ValueError):
                bench.summarize(rows[:-1] + [dict(rows[-1], **change)])

    def test_checks(self):
        self.assertTrue(bench.score_ops(json.dumps(bench.EXPECTED_OPS))["exact"])
        self.assertEqual(bench.score_sql("DELETE FROM customers")["passed"], 0)
        self.assertEqual(bench.score_sql("SELECT 1")["passed"], 0)
