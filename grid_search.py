from pathlib import Path
from pdf2image import convert_from_path
import requests
import time
import json
import pandas as pd
from typing import Dict, List
import numpy as np
from datetime import datetime


class OCRQualityGridSearch:
    def __init__(self, pdf_file: Path, output_base_dir: Path, ocr_url: str):
        self.pdf_file = Path(pdf_file)
        self.output_base_dir = Path(output_base_dir)
        self.ocr_url = ocr_url
        self.results = []
        # 添加实时统计变量
        self.current_test_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.total_processing_time = 0.0
        self.total_ocr_response_time = 0.0

    def generate_test_images(self, dpi: int, format: str, quality: int) -> List[Path]:
        """生成测试图片"""
        test_id = f"dpi{dpi}_{format.lower()}_q{quality}"
        output_dir = self.output_base_dir / test_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # 转换PDF为图片
        imgs = convert_from_path(
            self.pdf_file,
            dpi=dpi,
            use_pdftocairo=True,
            thread_count=4
        )

        # 保存图片
        img_paths = []
        filename = self.pdf_file.stem
        for i, img in enumerate(imgs):
            ext = '.jpg' if format.upper() == 'JPEG' else '.png'
            img_path = output_dir / f"{filename}_page_{i + 1}{ext}"

            if format.upper() == 'JPEG':
                img.save(img_path, "JPEG", quality=quality)
            else:
                img.save(img_path, "PNG")

            img_paths.append(img_path)

        return img_paths

    def call_ocr_service(self, image_path: Path, down_sample: float) -> Dict:
        """调用OCR服务并返回结果"""
        try:
            with open(image_path, "rb") as f:
                start_time = time.time()
                response = requests.post(
                    self.ocr_url,
                    files={"img": f},
                    data={"down_sample": down_sample},
                    timeout=30  # 设置超时时间
                )
                end_time = time.time()

            response_time = end_time - start_time

            if response.status_code == 200:
                result = response.json()
                return {
                    'success': True,
                    'result': result,
                    'response_time': response_time,
                    'status_code': response.status_code
                }
            else:
                return {
                    'success': False,
                    'error': f"HTTP {response.status_code}: {response.text}",
                    'response_time': response_time,
                    'status_code': response.status_code
                }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'response_time': 0,
                'status_code': None
            }

    def analyze_ocr_result(self, result: Dict) -> Dict:
        """分析OCR结果的质量指标"""
        if not result.get('success', False):
            return {'confidence': 0, 'word_count': 0, 'line_count': 0}

        # 这里需要根据您的OCR服务返回的实际数据结构进行调整
        ocr_data = result.get('result', {})

        # 提取质量指标（示例，需要根据实际API响应调整）
        confidence_scores = []
        word_count = 0
        line_count = 0

        # 假设OCR返回包含文本行和置信度
        if 'lines' in ocr_data:
            for line in ocr_data['lines']:
                line_count += 1
                if 'confidence' in line:
                    confidence_scores.append(line['confidence'])
                if 'words' in line:
                    word_count += len(line['words'])

        # 计算平均置信度
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0

        return {
            'avg_confidence': round(avg_confidence, 3),
            'word_count': word_count,
            'line_count': line_count,
            'has_text': word_count > 0  # 是否成功识别出文本
        }

    def test_parameter_combination(self, dpi: int, format: str, quality: int, down_sample: float) -> Dict:
        """测试单个参数组合"""
        start_time = time.time()

        try:
            # 1. 生成测试图片
            img_paths = self.generate_test_images(dpi, format, quality)

            # 2. 调用OCR服务（测试第一页）
            ocr_result = self.call_ocr_service(img_paths[0], down_sample)

            # 3. 分析结果质量
            quality_metrics = self.analyze_ocr_result(ocr_result) if ocr_result['success'] else {}

            # 4. 计算图片大小
            img_size = img_paths[0].stat().st_size if img_paths else 0

            processing_time = time.time() - start_time

            # 更新实时统计
            self.current_test_count += 1
            if ocr_result.get('success', False):
                self.success_count += 1
            else:
                self.failure_count += 1
            self.total_processing_time += processing_time
            self.total_ocr_response_time += ocr_result.get('response_time', 0)

            return {
                'dpi': dpi,
                'format': format,
                'quality': quality,
                'down_sample': down_sample,
                'img_size_kb': round(img_size / 1024, 2),
                'processing_time': round(processing_time, 2),
                'ocr_response_time': round(ocr_result.get('response_time', 0), 2),
                'ocr_success': ocr_result.get('success', False),
                'avg_confidence': quality_metrics.get('avg_confidence', 0),
                'word_count': quality_metrics.get('word_count', 0),
                'line_count': quality_metrics.get('line_count', 0),
                'has_text': quality_metrics.get('has_text', False),
                'error': ocr_result.get('error', '') if not ocr_result.get('success') else '',
                'success': ocr_result.get('success', False)
            }

        except Exception as e:
            processing_time = time.time() - start_time
            # 更新失败统计
            self.current_test_count += 1
            self.failure_count += 1
            self.total_processing_time += processing_time

            return {
                'dpi': dpi,
                'format': format,
                'quality': quality,
                'down_sample': down_sample,
                'error': str(e),
                'processing_time': round(processing_time, 2),
                'success': False
            }

    def display_real_time_stats(self):
        """显示实时统计信息"""
        if self.current_test_count == 0:
            return

        avg_processing_time = self.total_processing_time / self.current_test_count
        avg_ocr_time = self.total_ocr_response_time / self.current_test_count if self.current_test_count > 0 else 0
        success_rate = (self.success_count / self.current_test_count) * 100 if self.current_test_count > 0 else 0

        print(f"📊 实时统计: "
              f"测试数: {self.current_test_count} | "
              f"成功: {self.success_count} | "
              f"失败: {self.failure_count} | "
              f"成功率: {success_rate:.1f}% | "
              f"平均处理时间: {avg_processing_time:.2f}s | "
              f"平均OCR响应: {avg_ocr_time:.2f}s")

    def run_comprehensive_test(self, parameter_grid: Dict) -> pd.DataFrame:
        """运行完整的质量测试"""
        print(f"开始OCR质量测试: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"测试PDF: {self.pdf_file.name}")
        print(f"OCR服务: {self.ocr_url}")
        print(f"参数网格: {parameter_grid}")
        print("-" * 80)

        # 生成所有参数组合
        all_combinations = []
        for dpi in parameter_grid['dpi']:
            for format in parameter_grid['format']:
                for quality in parameter_grid['quality']:
                    for down_sample in parameter_grid['down_sample']:
                        if format.upper() == 'PNG' and quality != parameter_grid['quality'][0]:
                            continue
                        all_combinations.append((dpi, format, quality, down_sample))

        total_tests = len(all_combinations)
        start_time = time.time()

        # 测试所有组合
        for i, (dpi, format, quality, down_sample) in enumerate(all_combinations):
            test_start = time.time()
            print(f"\n🧪 测试 {i + 1}/{total_tests}: "
                  f"DPI={dpi}, Format={format}, Quality={quality}, DownSample={down_sample}")

            result = self.test_parameter_combination(dpi, format, quality, down_sample)
            self.results.append(result)

            # 实时显示关键指标
            if result['success']:
                print(f"✅ 成功: "
                      f"处理时间: {result['processing_time']}s | "
                      f"OCR响应: {result['ocr_response_time']}s | "
                      f"置信度: {result['avg_confidence']} | "
                      f"图片大小: {result['img_size_kb']}KB")
            else:
                print(f"❌ 失败: {result['error'][:100]}...")  # 只显示错误信息的前100字符

            # 每5个测试显示一次统计摘要
            if (i + 1) % 5 == 0 or (i + 1) == total_tests:
                self.display_real_time_stats()

            # 显示预计剩余时间
            elapsed_time = time.time() - start_time
            if i > 0:
                avg_time_per_test = elapsed_time / (i + 1)
                remaining_tests = total_tests - (i + 1)
                remaining_time = avg_time_per_test * remaining_tests
                print(f"⏰ 预计剩余时间: {remaining_time:.0f}s ({remaining_tests}个测试)")

        # 保存结果
        self.save_results()

        # 最终统计
        print(f"\n🎯 测试完成! 总耗时: {time.time() - start_time:.0f}s")
        self.display_real_time_stats()

        # 返回DataFrame
        df = pd.DataFrame(self.results)
        return df

    def save_results(self):
        """保存测试结果"""
        # 保存为JSON
        json_path = self.output_base_dir / "ocr_quality_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        # 保存为CSV
        df = pd.DataFrame(self.results)
        csv_path = self.output_base_dir / "ocr_quality_results.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')

        print(f"\n💾 结果已保存: {json_path}, {csv_path}")

    def generate_analysis_report(self, df: pd.DataFrame):
        """生成分析报告"""
        successful_tests = df[df['success'] == True]

        if len(successful_tests) == 0:
            print("没有成功的测试结果！")
            return

        print("\n" + "=" * 80)
        print("OCR质量测试分析报告")
        print("=" * 80)

        # 1. 最佳质量配置（最高置信度）
        best_quality = successful_tests.loc[successful_tests['avg_confidence'].idxmax()]
        print(f"\n🎯 最佳质量配置:")
        print(
            f"   配置: DPI={best_quality['dpi']}, Format={best_quality['format']}, Quality={best_quality['quality']}, DownSample={best_quality['down_sample']}")
        print(
            f"   结果: 置信度={best_quality['avg_confidence']}, 字数={best_quality['word_count']}, 图片大小={best_quality['img_size_kb']}KB")

        # 2. 最佳效率配置（质量/大小的最佳平衡）
        successful_tests['efficiency_score'] = successful_tests['avg_confidence'] / successful_tests['img_size_kb']
        best_efficiency = successful_tests.loc[successful_tests['efficiency_score'].idxmax()]
        print(f"\n⚡ 最佳效率配置:")
        print(
            f"   配置: DPI={best_efficiency['dpi']}, Format={best_efficiency['format']}, Quality={best_efficiency['quality']}, DownSample={best_efficiency['down_sample']}")
        print(
            f"   结果: 效率分={best_efficiency['efficiency_score']:.3f}, 置信度={best_efficiency['avg_confidence']}, 大小={best_efficiency['img_size_kb']}KB")

        # 3. 最快处理配置
        fastest = successful_tests.loc[successful_tests['processing_time'].idxmin()]
        print(f"\n🚀 最快处理配置:")
        print(
            f"   配置: DPI={fastest['dpi']}, Format={fastest['format']}, Quality={fastest['quality']}, DownSample={fastest['down_sample']}")
        print(
            f"   结果: 时间={fastest['processing_time']}s, 置信度={fastest['avg_confidence']}, 大小={fastest['img_size_kb']}KB")

        # 4. 统计信息
        print(f"\n📊 统计信息:")
        print(f"   总测试数: {len(df)}")
        print(f"   成功数: {len(successful_tests)}")
        print(f"   平均置信度: {successful_tests['avg_confidence'].mean():.3f}")
        print(f"   平均图片大小: {successful_tests['img_size_kb'].mean():.1f}KB")
        print(f"   平均处理时间: {successful_tests['processing_time'].mean():.2f}s")


# 使用示例
if __name__ == "__main__":
    # 配置测试参数
    parameter_grid = {
        'dpi': [100, 125, 150, 175, 200],  # DPI范围
        'format': ['JPEG'],  # 主要测试JPEG
        'quality': [50, 55, 60, 70, 80],  # 质量参数
        'down_sample': [0.4, 0.5, 0.6]  # 下采样率
    }

    # 创建测试实例
    tester = OCRQualityGridSearch(
        pdf_file=Path("/data3/yc/pdf2excel/pdfs/20250801102028.pdf"),
        output_base_dir=Path("./ocr_quality_test"),
        ocr_url="http://localhost:8801/headocr"  # 您的OCR服务地址
    )

    # 运行测试
    results_df = tester.run_comprehensive_test(parameter_grid)

    # 生成分析报告
    tester.generate_analysis_report(results_df)

    # 保存详细结果
    successful_df = results_df[results_df['success'] == True]
    if not successful_df.empty:
        print(f"\n📋 成功测试的详细结果:")
        print(successful_df[['dpi', 'format', 'quality', 'down_sample', 'img_size_kb', 'avg_confidence', 'word_count',
                             'processing_time']].to_string(index=False))
