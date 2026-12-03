#!/usr/bin/env python3
"""Five-section prompt skeleton for one NutriSecret segment (adapted from lymphloop-song-swap).

The product parts are fixed here and the agent may not change them: which images and their duty lines, the
"完全替换为…" target, the one-product count, the physics sentence, and each stage's product action (picked per shot
from references/product-rules.md). The agent fills every 【写…】 after looking at the segment's full-resolution frames.

  prompt_skeleton.py --product-form pouch_and_softgels --competitor "桌上的棕色玻璃滴剂瓶与黑色滴管" \
      --stage pouch_standing --stage pouch_pour_softgels --output RUN/prompts/S001-skeleton.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from asset_registry import PRODUCT_FORMS

IMG_ROLE = {
    'pouch_views': '用于提取单个NutriSecret深橄榄绿边框配米白正面自立拉链袋的外观、颜色、正面NutriSecret OIL OF OREGANO文字排版与草本插画，仅使用左侧正面视图，不采用双面拼图版式与浅灰色背景。',
    'pouch_hand_scale': '仅用于锁定单个NutriSecret自立拉链袋相对成年人手掌的真实尺寸比例与手握袋身一侧的抓握方式，绝不采用图中的写实浅肤色人手、双面拼图版式与浅灰色背景，画面中的手必须100%保持@视频1的人物肤色与画风质感。',
    'softgels_hand': '仅用于提取2粒半透明琥珀金色椭圆形软胶囊的外观、色泽质感与相对手指掌心的大小比例，绝不采用图中的写实浅肤色人手与浅灰色背景，画面中的手必须100%保持@视频1的人物肤色、3D动画或实拍质感。',
    'screen_page_reference': '用于手机屏幕上NutriSecret Shop商品详情页的版式与画面，不采用截图外边框。',
}
FORM_ZH = {
    'pouch': '1袋NutriSecret深橄榄绿配米白正面自立拉链袋',
    'pouch_views_only': '1袋NutriSecret深橄榄绿配米白正面自立拉链袋',
    'softgels': '2粒半透明琥珀金色椭圆形软胶囊',
    'pouch_and_softgels': '1袋NutriSecret深橄榄绿配米白正面自立拉链袋和2粒琥珀金色椭圆形软胶囊',
    'pouch_views_and_softgels': '1袋NutriSecret深橄榄绿配米白正面自立拉链袋和2粒琥珀金色椭圆形软胶囊',
    'screen_page': '手机屏幕上的NutriSecret Shop商品详情页',
    'ingredients': 'NutriSecret配方里的成分植物',
}
# Per-shot product action, one row of references/product-rules.md section 1 each.
ACTIONS = {
    'pouch_standing': '1袋深橄榄绿配米白正面的NutriSecret自立拉链袋底部稳立在原物的位置，正面朝镜头',
    'pouch_in_hand': '【写：哪只手（按画面左右）】握住NutriSecret自立拉链袋袋身，正面朝镜头，【写：动到哪】',
    'pouch_flat': '1袋NutriSecret自立拉链袋平放在【写：台面/双手掌心】上，正面朝镜头',
    'pouch_pour_softgels': '【写：哪只手】握着顶口已拉开的NutriSecret自立拉链袋微倾，正面朝镜头，将2粒半透明琥珀金色椭圆形软胶囊轻倒入【写：另一只手掌心/台面】',
    'softgels_in_hand': '【写：哪只手】掌心或指尖托着2粒半透明琥珀金色椭圆形软胶囊，【写：动到哪】',
    'take_softgels': '【写：哪只手】将2粒半透明琥珀金色椭圆形软胶囊送入口中自然吞服，【写：配合喝水或吞咽动作】',
    'hand_over_pouch': '【写：递的人】握着NutriSecret自立拉链袋一侧递出，【写：接的人】接住袋身另一侧，正面朝镜头',
    'pouch_with_softgels_still': '1袋NutriSecret自立拉链袋底部稳立在【写：台面】上，正面朝镜头，袋前平放2粒半透明琥珀金色椭圆形软胶囊',
    'screen_page': '【写：设备与手】，屏幕上是NutriSecret Shop商品详情页',
    'ingredient': '【写：成分植物的可见特征（见product-rules第4节）】',
    'anatomy_gut': '【写：去掉发光绿色淋巴管网，改为腹部肠道/消化道积滞与暗橙红发炎胀气光晕（保留人物3D画风、构图与脸颊轻微浮肿感）】',
    'no_product': '【写：画面里的人和动作】',
}
PHYSICS_POUCH = '自立拉链袋底部平展稳立、袋身微鼓有柔韧哑光塑料质感，正面文字清晰朝向镜头，与人物、台面同一种写实或动画光影质感。'
PHYSICS_SOFTGEL = '软胶囊为光滑圆润的半透明琥珀金色椭圆形，表面有自然环境反光，大小如成人大拇指指腹。'
CN = '一二三四五六七八九十'
SCALE_HOLE = ('大小参照：【写：画面里有人脸就先写产品和人脸的比例，再写和离产品最近的实际物体的比例——拿在手里写手掌占袋身多大、'
              '放在桌上写和旁边酒杯/水杯/餐盘/手机的比例；不拿竞品或任何要移除、替换的东西比；'
              '按 references/product-rules.md“每镜大小参照”的对照表，不写厘米】。')
SCALE_KEEP = '产品在每一镜里和人脸、手、身边物件的大小关系都一样，不忽大忽小；'
SCALE_VIDEO = '产品的大小不沿用原片里被替换容器的大小和手的张开幅度，按事件脚本里每一镜写的大小参照来画。'
# 竞品和要移除的东西在生成画面里不存在，拿它比等于让模型照竞品的大小画。注意：软胶囊/琥珀色是本品本身，不列入禁词。
NOT_A_REFERENCE = ('竞品', '原片', '原来', '原袋', '原瓶', '被替换', 'Lymphoria', 'lymphoria', 'Resilia', 'resilia', '淋巴', '棕色瓶', '玻璃瓶', '滴剂', '滴管', '滴瓶', '药瓶', '软糖', '片剂', '粉剂')
PRODUCT_WORDS = ('自立拉链袋', '自封袋', '包装袋', '产品袋', '软胶囊')
NO_PACKAGE_STAGES = ('no_product', 'ingredient', 'anatomy_gut', 'screen_page')


def stage_label(i):
    return CN[i - 1] if i <= 10 else ('十' + CN[i - 11] if i < 20 else str(i))


def has_package(product_form: str) -> bool:
    return product_form not in ('ingredients', 'screen_page')


def fixed_parts(product_form: str, competitor: str) -> list[str]:
    """Text the finished prompt must still contain verbatim (checked before submission)."""
    roles = PRODUCT_FORMS[product_form]
    parts = [f'完全替换为{FORM_ZH[product_form]}', f'完全移除原片中的{competitor}']
    if has_package(product_form):
        parts += [SCALE_VIDEO, SCALE_KEEP]
    parts += [f'@图片{i}{IMG_ROLE[role]}' for i, role in enumerate(roles, 1)]
    if product_form == 'ingredients':
        parts.remove(f'完全替换为{FORM_ZH[product_form]}')
        parts.append('完全替换为')
    if 'pouch_views' in roles:
        parts.append(PHYSICS_POUCH)
    if 'softgels_hand' in roles:
        parts.append(PHYSICS_SOFTGEL)
    return parts


def build(product_form: str, competitor: str, stages: list[str]) -> str:
    roles = PRODUCT_FORMS[product_form]
    has_scale = 'pouch_hand_scale' in roles
    lines = [f'# product-form: {product_form}', f'# competitor: {competitor}', f'# stages: {",".join(stages)}',
             '# 只填【写…】；产品部分（图的职责、替换目标、数量、物理句、每阶段产品动作）不改。', '',
             '【生成目标】',
             f'复刻@视频1的【写：几个镜头的景别切换、环境、人物神态与动作节奏】，将原片中的{competitor}完全替换为{FORM_ZH[product_form]}'
             + ('，并按@图片2的手掌比例写袋身大小与抓握。' if has_scale else '。'), '',
             '【参考素材职责】',
             f'@视频1用于复刻【写：人物长相服装、陈设、光线】、镜头切换机位与时机和手的运动轨迹，完全移除原片中的{competitor}及字幕。'
             + (SCALE_VIDEO if has_package(product_form) else '')]
    lines += [f'@图片{i}{IMG_ROLE[role]}' for i, role in enumerate(roles, 1)]
    physics = (PHYSICS_POUCH if 'pouch_views' in roles else '') + (PHYSICS_SOFTGEL if 'softgels_hand' in roles else '')
    if product_form == 'ingredients':
        lines[lines.index(next(l for l in lines if l.startswith('复刻@视频1')))] = (
            f'复刻@视频1的【写：几个镜头的景别切换、环境与运镜】，将原片中的{competitor}完全替换为【写：对应的我方成分植物（product-rules第4节）】，其余植物照原片。')
    product_line = '画面里没有任何产品包装。' if product_form == 'ingredients' else f'画面里只有{FORM_ZH[product_form]}。'
    lines += ['', '【主体与关系】', f'【写：光线、场景、看得见的人和手（年龄、肤色、衣服、站位）】。{product_line}{physics}', '',
              '【事件脚本】']
    for i, stage in enumerate(stages, 1):
        lines.append(f'# 阶段{stage_label(i)} = {stage}')
        lines.append(f'阶段{stage_label(i)}：{"切至" if i > 1 else ""}【写：景别和机位】。{ACTIONS[stage]}。{SCALE_HOLE if has_package(product_form) and stage not in NO_PACKAGE_STAGES else ""}【写：人物和镜头的其余动作】。结束时【写：产品和人的终态】。')
    has_hand_ref = ('pouch_hand_scale' in roles) or ('softgels_hand' in roles)
    lines += ['', '【保持一致】', ('全程没有产品包装；' if product_form == 'ingredients' else f'全程仅{FORM_ZH[product_form]}；')
              + ('袋身尺寸与手掌比例严格匹配@图片2；' if has_scale else '')
              + (SCALE_KEEP if has_package(product_form) else '')
              + ('双手必须全程保持@视频1的人物肤色与3D动画/实拍质感，绝不出现参考图中的写实浅肤色人手；' if has_hand_ref else '')
              + '人物面容服装、道具、空间方向与光线同@视频1一致；画面不显示字幕。']
    return '\n'.join(lines) + '\n'


def scale_problems(script: str, duties: str) -> list[str]:
    """Every 阶段 showing a pouch or softgels names an in-shot size reference (a face first, then the nearest real
    object), and never compares against the competitor or anything listed for removal."""
    errs = []
    removed = tuple(x.strip() for grp in re.findall(r'完全移除原片中的([^。]*?)(?:及字幕|。)', duties)
                    for x in re.split(r'[、，,]|和|与', grp) if len(x.strip()) >= 2)
    for label, text in re.findall(r'阶段([一二三四五六七八九十\d]+)[：:](.*?)(?=阶段[一二三四五六七八九十\d]+[：:]|\Z)', script, re.S):
        if not any(w in text for w in PRODUCT_WORDS):
            continue
        m = re.search(r'大小参照[：:]\s*([^。]*)', text)
        if not m or len(m.group(1).strip()) < 6:
            errs.append(f'阶段{label} 有产品，没写“大小参照：”——先写和人脸的比例，再写和离产品最近的实际物体（手掌、水杯、酒杯、手机等）的比例')
            continue
        bad = [w for w in NOT_A_REFERENCE + removed if w in m.group(1)]
        if bad:
            errs.append(f'阶段{label} 的大小参照拿“{bad[0]}”比：竞品和要移除、替换的东西在生成画面里不存在，不能当参照——先找人脸，再找离产品最近的实际物体')
    return errs


def strip_comments(text: str) -> str:
    return '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#')).strip()


def check_against_skeleton(prompt: str, skeleton: str) -> None:
    """The finished prompt keeps every fixed product part and has nothing left to fill."""
    header = dict(re.findall(r'^# (product-form|competitor): (.*)$', skeleton, re.M))
    body = strip_comments(prompt)
    if '【写' in body:
        raise ValueError('prompt still has unfilled 【写…】 parts')
    missing = [part for part in fixed_parts(header['product-form'], header['competitor']) if part not in body]
    if missing:
        raise ValueError('prompt changed fixed product parts from the skeleton: ' + ' | '.join(missing))
    stages = re.findall(r'^# 阶段\S+ = (\S+)$', skeleton, re.M)
    for stage in stages:
        fixed = [chunk for chunk in re.split(r'【写[^】]*】', ACTIONS[stage]) if len(chunk.strip('，。 ')) >= 4]
        if any(chunk.strip('，。 ') not in body for chunk in fixed):
            raise ValueError(f'stage action {stage} was rewritten; keep the product action from product-rules')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--product-form', required=True, choices=sorted(PRODUCT_FORMS))
    parser.add_argument('--competitor', required=True, help='Every competitor item visible in the segment, as it looks')
    parser.add_argument('--stage', action='append', required=True, choices=sorted(ACTIONS), help='One per shot, in order')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build(args.product_form, args.competitor.strip('。 '), args.stage), encoding='utf-8')
    print(json.dumps({'skeleton': str(args.output.resolve()), 'stages': len(args.stage)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
