"""使用离线号码元数据辨认额外的国际号码。"""

import phonenumbers


def is_possible_international(number: str) -> bool:
    try:
        parsed = phonenumbers.parse(number, None)
    except phonenumbers.NumberParseException:
        return False
    return phonenumbers.is_possible_number(parsed)
