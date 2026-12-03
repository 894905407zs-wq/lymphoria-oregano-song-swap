"""Agent-written five-section prompts: fixed product parts from the skeleton. No API requests."""
import unittest

import prompt_skeleton as ps
import workflow

COMPETITOR = "台面上的棕色玻璃滴剂瓶和黑色胶头滴管"


def filled(skeleton):
    body = ps.strip_comments(skeleton)
    for marker, text in (("【写：哪只手】", "右手"), ("【写：台面】", "浅色台面")):
        body = body.replace(marker, text)
    import re
    return re.sub(r"【写[^】]*】", "暖光浴室台面上的写实画面", body)


class SkeletonTests(unittest.TestCase):
    def test_skeleton_fill_passes_both_checks(self):
        skeleton = ps.build("box_and_sachet", COMPETITOR, ["carton_standing", "pull_from_carton", "sealed_flat"])
        self.assertIn("【写", skeleton)
        prompt = filled(skeleton)
        ps.check_against_skeleton(prompt, skeleton)
        self.assertEqual(workflow.check_five_section_prompt(prompt, 3, "S1"), [])

    def test_unfilled_or_changed_product_parts_are_rejected(self):
        skeleton = ps.build("box", COMPETITOR, ["carton_in_hand"])
        with self.assertRaisesRegex(ValueError, "unfilled"):
            ps.check_against_skeleton(ps.strip_comments(skeleton), skeleton)
        prompt = filled(skeleton)
        for old, new in (("盒宽撑满虎口", "大小合适"), ("完全替换为1盒", "替换为纸盒"), ("五指包握纸盒左右两侧", "单手拿着纸盒")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                ps.check_against_skeleton(prompt.replace(old, new), skeleton)

    def test_each_form_names_exactly_its_images(self):
        for form, count in (("box", 2), ("sachet", 1), ("opened_sachet", 1), ("box_and_opened_sachet", 3),
                            ("sachet_and_opened_sachet", 2)):
            with self.subTest(form=form):
                prompt = filled(ps.build(form, COMPETITOR, ["no_product"]))
                workflow.check_five_section_prompt(prompt, count, "S1")
                self.assertNotIn(f"@图片{count + 1}", prompt)

    def test_every_package_stage_names_an_in_shot_size_reference(self):
        # user 2026-11-25: product grows and shrinks between shots; each shot compares it with a face first, then the
        # nearest real object -- never with the competitor
        skeleton = ps.build("box_and_sachet", COMPETITOR, ["carton_standing", "pull_from_carton", "no_product"])
        self.assertEqual(skeleton.count("大小参照：【写"), 2)
        self.assertIn(ps.SCALE_VIDEO, skeleton)
        self.assertIn(ps.SCALE_KEEP, skeleton)
        prompt = filled(skeleton)
        good = "大小参照：纸盒比她的手掌略宽，盒高约到她下巴到眉毛的距离。"
        prompt = prompt.replace("大小参照：暖光浴室台面上的写实画面。", good)
        self.assertEqual(workflow.check_five_section_prompt(prompt, 3, "S1"), [])
        for bad, why in ((prompt.replace(good, "", 1), "没写"), (prompt.replace(good, "大小参照：纸盒和原片里的瓶子一样大，比手掌略宽。", 1), "不能当参照"),
                         (prompt.replace("不忽大忽小", "大小不变"), "忽大忽小"), (prompt.replace(ps.SCALE_VIDEO, ""), "不沿用")):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                workflow.check_five_section_prompt(bad, 3, "S1")
        with self.assertRaises(ValueError):
            ps.check_against_skeleton(prompt.replace(ps.SCALE_VIDEO, ""), skeleton)
        # anything listed for removal is not a reference either
        other = filled(ps.build("box", "绿色玻璃小瓶和银色瓶盖", ["carton_in_hand"])).replace(
            "大小参照：暖光浴室台面上的写实画面。", "大小参照：纸盒比绿色玻璃小瓶高一截，比他的手掌略宽。")
        with self.assertRaisesRegex(ValueError, "绿色玻璃小瓶"):
            workflow.check_five_section_prompt(other, 2, "S1")

    def test_sip_stage_keeps_closed_lips(self):
        skeleton = ps.build("opened_sachet", COMPETITOR, ["sip_opened"])
        self.assertIn("合拢的双唇含住开口轻抿", skeleton)
        with self.assertRaisesRegex(ValueError, "sip_opened"):
            ps.check_against_skeleton(filled(skeleton).replace("合拢的双唇含住开口轻抿", "张嘴喝"), skeleton)


if __name__ == "__main__":
    unittest.main()
