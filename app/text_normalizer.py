"""
Korean Text Normalizer - 숫자/영어를 한국어 발음으로 변환

TTS 생성 전에 텍스트를 정규화하여 자연스러운 발음 생성
- 숫자 → 한국어 (1400 → 천사백)
- 영어 약어 → 한국어 (CEO → 씨이오)
- 단위 → 한국어 (100km → 백킬로미터)
- 특수문자 정리
"""
import re
from typing import Optional


class KoreanTextNormalizer:
    """한국어 텍스트 정규화"""

    def __init__(self):
        # 숫자 매핑
        self.digits = {
            '0': '영', '1': '일', '2': '이', '3': '삼', '4': '사',
            '5': '오', '6': '육', '7': '칠', '8': '팔', '9': '구'
        }
        self.units = ['', '십', '백', '천']
        self.large_units = ['', '만', '억', '조', '경']

        # 영어 약어/단어 → 한국어 발음
        self.english_words = {
            # 약어
            'CEO': '씨이오',
            'CFO': '씨에프오',
            'CTO': '씨티오',
            'AI': '에이아이',
            'IT': '아이티',
            'UN': '유엔',
            'EU': '이유',
            'USA': '유에스에이',
            'UK': '유케이',
            'NBA': '엔비에이',
            'FIFA': '피파',
            'WHO': '더블유에이치오',
            'GDP': '지디피',
            'IMF': '아이엠에프',
            'OECD': '오이씨디',

            # 기술 용어
            'USB': '유에스비',
            'GPS': '지피에스',
            'DNA': '디엔에이',
            'RNA': '알엔에이',
            'WiFi': '와이파이',
            'WIFI': '와이파이',
            'LTE': '엘티이',
            'API': '에이피아이',
            'URL': '유알엘',
            'PDF': '피디에프',
            'HTML': '에이치티엠엘',
            'CSS': '씨에스에스',
            'VR': '브이알',
            'AR': '에이알',
            'IoT': '아이오티',
            'SSD': '에스에스디',
            'HDD': '에이치디디',
            'CPU': '씨피유',
            'GPU': '지피유',
            'RAM': '램',
            'ROM': '롬',

            # 브랜드/서비스
            'YouTube': '유튜브',
            'Google': '구글',
            'Apple': '애플',
            'Microsoft': '마이크로소프트',
            'Amazon': '아마존',
            'Netflix': '넷플릭스',
            'Facebook': '페이스북',
            'Instagram': '인스타그램',
            'Twitter': '트위터',
            'TikTok': '틱톡',
            'Kakao': '카카오',
            'Naver': '네이버',
            'Samsung': '삼성',
            'LG': '엘지',
            'Hyundai': '현대',
            'Tesla': '테슬라',
            'BMW': '비엠더블유',
            'iPhone': '아이폰',
            'iPad': '아이패드',
            'Android': '안드로이드',

            # 일반 단어
            'vs': '대',
            'VS': '대',
            'OK': '오케이',
            'ok': '오케이',
            'Yes': '예스',
            'No': '노',
            'Hi': '하이',
            'Hello': '헬로',
            'Thank': '땡크',
            'Sorry': '쏘리',
            'Mr': '미스터',
            'Mrs': '미세스',
            'Miss': '미스',
            'Dr': '닥터',
            'Prof': '프로페서',

            # 시간 관련
            'AM': '오전',
            'PM': '오후',
            'BC': '기원전',
            'AD': '기원후',
        }

        # 단위 변환
        self.unit_words = {
            # 길이
            'km': '킬로미터',
            'cm': '센티미터',
            'mm': '밀리미터',
            'm': '미터',
            'inch': '인치',
            'ft': '피트',
            'mile': '마일',

            # 무게
            'kg': '킬로그램',
            'g': '그램',
            'mg': '밀리그램',
            't': '톤',
            'lb': '파운드',
            'oz': '온스',

            # 부피
            'L': '리터',
            'l': '리터',
            'ml': '밀리리터',
            'mL': '밀리리터',
            'cc': '씨씨',

            # 온도
            '°C': '도',
            '℃': '도',
            '°F': '화씨',
            '℉': '화씨',

            # 기타
            '%': '퍼센트',
            '$': '달러',
            '€': '유로',
            '£': '파운드',
            '¥': '엔',
            '₩': '원',
            'Hz': '헤르츠',
            'kHz': '킬로헤르츠',
            'MHz': '메가헤르츠',
            'GHz': '기가헤르츠',
            'GB': '기가바이트',
            'MB': '메가바이트',
            'KB': '킬로바이트',
            'TB': '테라바이트',
        }

        # 특수문자 정리
        self.special_chars = {
            '>>': '',
            '<<': '',
            '->': '',
            '<-': '',
            '=>': '',
            '...': '.',
            '..': '.',
            '~': '',
            '&': '그리고',
            '#': '넘버',
            '@': '앳',
            '*': '',
            '「': '',
            '」': '',
            '『': '',
            '』': '',
            '【': '',
            '】': '',
            '〈': '',
            '〉': '',
        }

        # 서수 패턴
        self.ordinal_suffixes = {
            '1st': '첫 번째',
            '2nd': '두 번째',
            '3rd': '세 번째',
            '1번째': '첫 번째',
            '2번째': '두 번째',
            '3번째': '세 번째',
        }

    def normalize(self, text: str) -> str:
        """
        텍스트 정규화 수행

        Args:
            text: 원본 텍스트

        Returns:
            정규화된 텍스트
        """
        if not text:
            return text

        original = text

        # 1. 특수문자 정리
        for char, replacement in self.special_chars.items():
            text = text.replace(char, replacement)

        # 2. 서수 변환
        for pattern, replacement in self.ordinal_suffixes.items():
            text = text.replace(pattern, replacement)

        # 3. 영어 단어/약어 → 한국어 (긴 것부터)
        for eng, kor in sorted(self.english_words.items(), key=lambda x: -len(x[0])):
            # 단어 경계를 고려한 치환
            pattern = r'\b' + re.escape(eng) + r'\b'
            text = re.sub(pattern, kor, text, flags=re.IGNORECASE)

        # 4. 숫자 + 단위 → 한국어 (긴 단위부터)
        for unit, kor_unit in sorted(self.unit_words.items(), key=lambda x: -len(x[0])):
            # 소수점 포함 숫자 + 단위
            pattern = r'(\d+(?:,\d{3})*(?:\.\d+)?)\s*' + re.escape(unit) + r'(?![a-zA-Z])'
            text = re.sub(pattern, lambda m: self._number_to_korean(m.group(1)) + kor_unit, text)

        # 5. 연도 변환 (1400년, 2024년 등)
        text = re.sub(r'(\d{1,4})년', lambda m: self._number_to_korean(m.group(1)) + '년', text)

        # 6. 월/일 변환
        text = re.sub(r'(\d{1,2})월', lambda m: self._number_to_korean(m.group(1)) + '월', text)
        text = re.sub(r'(\d{1,2})일', lambda m: self._number_to_korean(m.group(1)) + '일', text)

        # 7. 시간 변환
        text = re.sub(r'(\d{1,2})시', lambda m: self._number_to_korean(m.group(1)) + '시', text)
        text = re.sub(r'(\d{1,2})분', lambda m: self._number_to_korean(m.group(1)) + '분', text)
        text = re.sub(r'(\d{1,2})초', lambda m: self._number_to_korean(m.group(1)) + '초', text)

        # 8. 나이 변환
        text = re.sub(r'(\d{1,3})세', lambda m: self._number_to_korean(m.group(1)) + '세', text)
        text = re.sub(r'(\d{1,3})살', lambda m: self._number_to_korean(m.group(1)) + '살', text)

        # 9. 순서 변환 (1번, 2회 등)
        text = re.sub(r'(\d+)번', lambda m: self._number_to_korean(m.group(1)) + '번', text)
        text = re.sub(r'(\d+)회', lambda m: self._number_to_korean(m.group(1)) + '회', text)
        text = re.sub(r'(\d+)차', lambda m: self._number_to_korean(m.group(1)) + '차', text)
        text = re.sub(r'(\d+)명', lambda m: self._number_to_korean(m.group(1)) + '명', text)
        text = re.sub(r'(\d+)개', lambda m: self._number_to_korean(m.group(1)) + '개', text)

        # 10. 일반 숫자 변환 (단독으로 있는 숫자)
        text = re.sub(r'\b(\d+(?:,\d{3})*)\b', lambda m: self._number_to_korean(m.group(1)), text)

        # 11. 연속 공백 정리
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def _number_to_korean(self, num_str: str) -> str:
        """
        숫자를 한국어로 변환

        Args:
            num_str: 숫자 문자열 (쉼표 포함 가능)

        Returns:
            한국어 숫자
        """
        # 쉼표 제거
        num_str = num_str.replace(',', '')

        # 소수점 처리
        if '.' in num_str:
            integer_part, decimal_part = num_str.split('.', 1)
            int_korean = self._integer_to_korean(integer_part)
            dec_korean = ''.join(self.digits.get(d, d) for d in decimal_part)
            return int_korean + '점' + dec_korean

        return self._integer_to_korean(num_str)

    def _integer_to_korean(self, num_str: str) -> str:
        """
        정수를 한국어로 변환

        Args:
            num_str: 정수 문자열

        Returns:
            한국어 숫자
        """
        try:
            num = int(num_str)
        except ValueError:
            return num_str

        if num == 0:
            return '영'

        if num < 0:
            return '마이너스 ' + self._integer_to_korean(str(-num))

        result = ''
        chunk_idx = 0

        while num > 0:
            chunk = num % 10000
            if chunk > 0:
                chunk_korean = self._chunk_to_korean(chunk)
                result = chunk_korean + self.large_units[chunk_idx] + result
            num //= 10000
            chunk_idx += 1

        return result

    def _chunk_to_korean(self, n: int) -> str:
        """
        4자리 이하 숫자를 한국어로 변환

        Args:
            n: 0~9999 사이의 숫자

        Returns:
            한국어 숫자
        """
        if n == 0:
            return ''

        result = ''
        unit_idx = 0

        while n > 0:
            digit = n % 10
            if digit > 0:
                # '일십', '일백', '일천' 대신 '십', '백', '천' 사용
                if digit == 1 and unit_idx > 0:
                    result = self.units[unit_idx] + result
                else:
                    result = self.digits[str(digit)] + self.units[unit_idx] + result
            n //= 10
            unit_idx += 1

        return result


# 싱글톤 인스턴스
_normalizer: Optional[KoreanTextNormalizer] = None


def get_normalizer() -> KoreanTextNormalizer:
    """KoreanTextNormalizer 싱글톤 인스턴스"""
    global _normalizer
    if _normalizer is None:
        _normalizer = KoreanTextNormalizer()
    return _normalizer


def normalize_korean_text(text: str) -> str:
    """
    한국어 텍스트 정규화 (편의 함수)

    Args:
        text: 원본 텍스트

    Returns:
        정규화된 텍스트

    Examples:
        >>> normalize_korean_text("1400년 전")
        '천사백년 전'
        >>> normalize_korean_text("CEO가 100% 확신")
        '씨이오가 백퍼센트 확신'
    """
    return get_normalizer().normalize(text)


# 테스트
if __name__ == "__main__":
    test_cases = [
        "왕가의 절대적 권위는 1400년 전 예언자의 가르침에 기반합니다.",
        "CEO가 2024년 실적을 발표했습니다.",
        "AI 기술이 100% 성장했습니다.",
        "서울에서 부산까지 400km 거리입니다.",
        "오늘 기온은 25°C입니다.",
        "YouTube에서 1000만 조회수를 달성했습니다.",
        "그는 35세 남성입니다.",
        "3월 15일 10시 30분에 만나요.",
        "1번째 시도에서 성공했습니다.",
    ]

    normalizer = KoreanTextNormalizer()

    print("=" * 60)
    print("Korean Text Normalizer Test")
    print("=" * 60)

    for text in test_cases:
        normalized = normalizer.normalize(text)
        print(f"\n입력: {text}")
        print(f"출력: {normalized}")
