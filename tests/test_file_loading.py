import io
import unittest

from app import load_data


class UploadedData:
    def __init__(self, name, content):
        self.name = name
        self._content = content

    def read(self, *args, **kwargs):
        return self._content.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        return self._content.seek(*args, **kwargs)

    def getvalue(self):
        return self._content.getvalue()


class FileLoadingTests(unittest.TestCase):
    def test_csv_is_loaded_by_extension(self):
        uploaded = UploadedData("sales.csv", io.BytesIO(b"product,value\nA,10\n"))

        result = load_data(uploaded)

        self.assertEqual(result.to_dict("records"), [{"product": "A", "value": 10}])

    def test_revenue_is_derived_for_retail_columns(self):
        uploaded = UploadedData("retail.csv", io.BytesIO(b"Quantity,Price\n2,3.5\n"))

        result = load_data(uploaded)

        self.assertEqual(result["Revenue"].tolist(), [7.0])

    def test_unsupported_extension_has_actionable_error(self):
        uploaded = UploadedData("sales.txt", io.BytesIO(b"not tabular"))

        with self.assertRaisesRegex(ValueError, "不支持的文件类型"):
            load_data(uploaded)

    def test_gbk_csv_with_chinese_columns_is_loaded(self):
        content = "产品,销售额\r\n甲,10\r\n乙,20\r\n".encode("gb18030")
        uploaded = UploadedData("sales.csv", io.BytesIO(content))

        result = load_data(uploaded)

        self.assertEqual(result.to_dict("records"), [{"产品": "甲", "销售额": 10}, {"产品": "乙", "销售额": 20}])

    def test_utf16_csv_with_bom_is_loaded(self):
        content = "产品,销售额\r\n甲,10\r\n".encode("utf-16")
        uploaded = UploadedData("sales.csv", io.BytesIO(content))

        result = load_data(uploaded)

        self.assertEqual(result.to_dict("records"), [{"产品": "甲", "销售额": 10}])
