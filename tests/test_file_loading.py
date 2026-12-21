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
