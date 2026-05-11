"""viajson 模块单元测试 — 测试 VIA/COCO/YOLO 格式转换的纯逻辑函数"""

import json
import os
import sys
import tempfile

# 将项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.viajson.via2coco import init_coco, findlabelnum


class TestInitCoco:
    """测试 init_coco — COCO 数据结构初始化"""

    def test_basic_structure(self):
        categories = {"cat": 0, "dog": 0}
        result = init_coco(categories, "animal")

        assert "images" in result
        assert "annotations" in result
        assert "categories" in result
        assert "info" in result
        assert "licenses" in result
        assert result["images"] == []
        assert result["annotations"] == []

    def test_categories_count(self):
        categories = {"cat": 0, "dog": 0, "bird": 0}
        result = init_coco(categories, "animal")
        assert len(result["categories"]) == 3

    def test_category_structure(self):
        categories = {"cat": 0}
        result = init_coco(categories, "animal")
        cat = result["categories"][0]
        assert cat["name"] == "cat"
        assert cat["supercategory"] == "animal"
        assert "id" in cat

    def test_empty_categories(self):
        result = init_coco({}, "empty")
        assert result["categories"] == []


class TestFindlabelnum:
    """测试 findlabelnum — 标签名到 ID 的映射"""

    def test_first_key(self):
        assert findlabelnum("cat", {"cat": 0, "dog": 0}) == 1

    def test_second_key(self):
        assert findlabelnum("dog", {"cat": 0, "dog": 0}) == 2

    def test_third_key(self):
        assert findlabelnum("bird", {"cat": 0, "dog": 0, "bird": 0}) == 3

    def test_not_found_asserts(self):
        try:
            findlabelnum("elephant", {"cat": 0})
            assert False, "Should have raised AssertionError"
        except AssertionError:
            pass


class TestPrintStatistics:
    """测试 print_statistics — COCO 标签统计分析"""

    def _make_coco_json(self, tmpdir, filename, images, categories, annotations):
        """创建临时 COCO JSON 文件"""
        path = os.path.join(tmpdir, filename)
        data = {
            "images": images,
            "categories": categories,
            "annotations": annotations,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def test_basic_count(self):
        """测试基本的标签计数逻辑"""
        from scripts.calimgs.coco_label import print_statistics

        with tempfile.TemporaryDirectory() as tmpdir:
            images = [
                {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 480},
            ]
            categories = [
                {"id": 1, "name": "cat"},
                {"id": 2, "name": "dog"},
            ]
            annotations = [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [60, 10, 50, 50]},
                {"id": 3, "image_id": 2, "category_id": 2, "bbox": [20, 20, 80, 80]},
            ]

            self._make_coco_json(tmpdir, "coco_test.json", images, categories, annotations)

            res, usage_count, scatter, line, bar = print_statistics(tmpdir, rule="")

            # res 是 2D list，每行 [标签名, 框数, 图片数, 平均占比]
            assert len(res) >= 2  # 至少有 cat, dog + 汇总行

            # 找到 cat 行
            cat_row = [r for r in res if r[0] == "cat"]
            assert len(cat_row) == 1
            assert cat_row[0][1] == 2  # 2 个框
            assert cat_row[0][2] == 1  # 1 张图

            dog_row = [r for r in res if r[0] == "dog"]
            assert dog_row[0][1] == 1
            assert dog_row[0][2] == 1

    def test_image_id_str_int_mismatch(self):
        """测试 image_id 类型不一致（str/int）的情况"""
        from scripts.calimgs.coco_label import print_statistics

        with tempfile.TemporaryDirectory() as tmpdir:
            images = [
                {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480},
            ]
            categories = [
                {"id": 1, "name": "cat"},
            ]
            # image_id 故意用字符串
            annotations = [
                {"id": 1, "image_id": "1", "category_id": 1, "bbox": [10, 10, 50, 50]},
            ]

            self._make_coco_json(tmpdir, "coco_mixed.json", images, categories, annotations)

            # 不应抛出 KeyError
            res, usage_count, scatter, line, bar = print_statistics(tmpdir, rule="")

            cat_row = [r for r in res if r[0] == "cat"]
            assert cat_row[0][1] == 1  # 正确计数
            assert cat_row[0][2] == 1  # 图片数正确

    def test_rule_filter(self):
        """测试 rule 参数过滤目录"""
        from scripts.calimgs.coco_label import print_statistics

        with tempfile.TemporaryDirectory() as tmpdir:
            # 创建子目录（带 rule 匹配和不匹配的）
            match_dir = os.path.join(tmpdir, "match_rule")
            nomatch_dir = os.path.join(tmpdir, "other")
            os.makedirs(match_dir)
            os.makedirs(nomatch_dir)

            images = [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}]
            categories = [{"id": 1, "name": "cat"}]
            annotations = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]}]

            self._make_coco_json(match_dir, "coco_test.json", images, categories, annotations)
            self._make_coco_json(nomatch_dir, "coco_ignore.json", images, categories, annotations)

            # rule 匹配 match_dir
            res, usage_count, _, _, _ = print_statistics(tmpdir, rule="match")

            # 应该只统计 match_dir 中的文件
            cat_row = [r for r in res if r[0] == "cat"]
            assert cat_row[0][1] == 1  # 只有 match_dir 的 1 个框被统计

    def test_plot_returns(self):
        """测试 plot 返回正确的 Gradio 图表组件"""
        from scripts.calimgs.coco_label import plot

        test_data = [["cat", 10], ["dog", 5], ["bird", 3], ["汇总", 18]]
        scatter, line_plot, bar_plot = plot(test_data)

        # 返回三个 Gradio Plot 组件
        assert scatter is not None
        assert line_plot is not None
        assert bar_plot is not None
