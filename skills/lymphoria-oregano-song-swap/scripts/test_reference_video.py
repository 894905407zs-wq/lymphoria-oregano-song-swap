"""Video-reference generation (schema 5) and the five-section prompt gate. No API requests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import asset_registry as assets
import generation_runtime as runtime
import reference_video as refvid
from runtime_state import file_sha256
import workflow

GOOD = """【生成目标】
复刻@视频1的近景到特写切换、浴室台面环境与手部动作，将台面上棕色滴管瓶完全替换为1盒青绿色LymphLoop纸盒。

【参考素材职责】
@视频1用于复刻台面陈设、光线、镜头切换时机和手的运动，完全移除原片中的棕色滴管瓶及字幕。产品的大小不沿用原片里被替换容器的大小和手的张开幅度，按事件脚本里每一镜写的大小参照来画。
@图片1用于提取单个青绿色纸盒的外观与正面标志，不采用九宫格版式和白底。
@图片2仅用于锁定纸盒相对手掌的比例（盒宽撑满虎口）与握法，不采用图中的手和背景。

【主体与关系】
暖光浴室，大理石台面；台面上仅立1盒青绿色纸盒，正面朝镜头。

【事件脚本】
阶段一：近景平拍台面。青绿色纸盒立在台面中央，暖光从左侧照来。大小参照：纸盒比旁边的玻璃漱口杯略宽，高出约三分之一。结束时纸盒正面朝镜头。
阶段二：切至特写。一只手从右侧伸来，五指包握纸盒左右两侧拿起。大小参照：纸盒比这只手的手掌略宽，拇指和四指张开到一整掌宽才包住盒身两侧。结束时纸盒在手中正面朝镜头。

【保持一致】
全程仅1盒纸盒，盒宽与手掌比例同@图片2；产品在每一镜里和人脸、手、身边物件的大小关系都一样，不忽大忽小；光线和台面同@视频1；画面不显示字幕。"""


class FiveSectionPromptTests(unittest.TestCase):
    def test_good_prompt_passes(self):
        self.assertEqual(workflow.check_five_section_prompt(GOOD, 2, "S1"), [])

    def test_rejections(self):
        cases = {
            "five sections": GOOD.replace("【保持一致】", "【一致】"),
            "@图片2": GOOD.replace("@图片2仅用于", "图2仅用于"),
            "only 1 images": GOOD,
            "API parameters": GOOD.replace("暖光浴室", "竖版9:16暖光浴室"),
            "seconds": GOOD.replace("阶段一：近景", "阶段一：0-2秒近景"),
            "dropper": GOOD.replace("暖光浴室", "暖光浴室，桌上一根滴管"),
            "tearing": GOOD.replace("拿起。", "拿起并撕开条包。"),
            "positive only": GOOD.replace("暖光从左侧照来", "没有任何瓶子"),
            "结束时": GOOD.replace("结束时纸盒在手中正面朝镜头。", ""),
            "centimetres": GOOD.replace("盒宽撑满虎口", "盒宽10厘米"),
            "没写": GOOD.replace("大小参照：纸盒比这只手的手掌略宽，拇指和四指张开到一整掌宽才包住盒身两侧。", ""),
            "不能当参照": GOOD.replace("纸盒比旁边的玻璃漱口杯略宽", "纸盒比原片里的瓶子略宽"),
            "完全移除": GOOD.replace("完全移除原片中的棕色滴管瓶及字幕", "保留其余画面"),
        }
        for reason, prompt in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason if reason != "only 1 images" else "@图片2"):
                workflow.check_five_section_prompt(prompt, 1 if reason == "only 1 images" else 2, "S1")

    def test_long_five_section_prompt_is_kept_and_only_reported(self):
        self.assertEqual(workflow.check_five_section_prompt(GOOD.replace("暖光浴室", "暖光浴室" + "，木质台面" * 60), 2, "S1"), [])
        self.assertTrue(workflow.check_five_section_prompt(GOOD.replace("暖光浴室", "暖光浴室" + "，木质台面" * 200), 2, "S1"))


class ProductFormTests(unittest.TestCase):
    def test_forms_load_real_photos_in_upload_order(self):
        root = assets.ROOT / "assets" / "product"
        expect = {"box": ["carton-views.jpg", "carton-hand-scale.jpg"], "sachet": ["sealed-packet-hand.jpg"],
                  "opened_sachet": ["opened-packet-hand.jpg"],
                  "sachet_and_opened_sachet": ["sealed-packet-hand.jpg", "opened-packet-hand.jpg"],
                  "box_and_opened_sachet": ["carton-views.jpg", "carton-hand-scale.jpg", "opened-packet-hand.jpg"]}
        for form, names in expect.items():
            with self.subTest(form=form):
                paths, prompt = assets.analysis_context("reverse", form, [], "Reverse")
                self.assertEqual(paths, [(root / n).resolve() for n in names])
                self.assertIn("Never tear", prompt)


class ReferenceReceiptAndUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.clip = self.root / "clip.mp4"; self.clip.write_bytes(b"clip")
        self.ref = self.root / "ref.mp4"; self.ref.write_bytes(b"ref")
        self.receipt = self.root / "ref.json"

    def tearDown(self):
        self.temp.cleanup()

    def write(self, **over):
        data = {"schema_version": refvid.SCHEMA, "status": "ready", "target_clip_sha256": file_sha256(self.clip),
                "output_sha256": file_sha256(self.ref), "duration": 6, **over}
        self.receipt.write_text(json.dumps(data))

    def test_receipt_binds_clip_reference_and_duration(self):
        self.write()
        refvid.validate(self.receipt, self.ref, self.clip, 6)
        for over, message in (({"status": "captions_left"}, "captions"), ({"duration": 7}, "length"),
                              ({"target_clip_sha256": "x"}, "target clip"), ({"output_sha256": "x"}, "changed")):
            self.write(**over)
            with self.subTest(over=over), self.assertRaisesRegex(ValueError, message):
                refvid.validate(self.receipt, self.ref, self.clip, 6)

    def test_video_goes_to_video_upload_and_comes_first(self):
        job = {"reference_video": str(self.ref), "reference_assets": ["a.jpg", "b.jpg"]}
        self.assertEqual(runtime.uploaded_files(job), [str(self.ref), "a.jpg", "b.jpg"])
        backend = runtime.Backend(workflow, "key", None)
        with patch.object(workflow, "upload_video", return_value="https://cdn/v.mp4") as video, \
             patch.object(workflow, "upload_image", return_value="https://cdn/i.jpg") as image:
            self.assertEqual(backend.upload(self.ref), "https://cdn/v.mp4")
            self.assertEqual(backend.upload(self.root / "x.jpg"), "https://cdn/i.jpg")
        video.assert_called_once(); image.assert_called_once()


if __name__ == "__main__":
    unittest.main()
