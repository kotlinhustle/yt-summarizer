from youtube_transcript_api import YouTubeTranscriptApi
import sys

def check_video_transcripts(video_id):
    print(f"--- Отчет для видео ID: {video_id} ---")
    try:
        # В версии 1.2.4 используем экземпляр класса и метод 'list'
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        
        print("\n[Доступные транскрипты]:")
        for transcript in transcript_list:
            type_str = "Ручные" if not transcript.is_generated else "Автоматические"
            print(f"- Язык: {transcript.language} (код: {transcript.language_code})")
            print(f"  Тип: {type_str}")
            print(f"  Можно ли перевести: {transcript.is_translatable}")
            if transcript.is_translatable:
                # Показываем несколько первых доступных языков для перевода, если есть
                translation_codes = [lang.language_code for lang in transcript.translation_languages[:5]]
                print(f"  Примеры языков для перевода: {', '.join(translation_codes)}...")
            print("-" * 30)

        # Попробуем найти конкретные языки, которые мы используем в боте
        print("\n[Проверка логики бота]:")
        try:
            ru_transcript = transcript_list.find_transcript(['ru'])
            print(f"✅ Русский (ru) найден ({'Авто' if ru_transcript.is_generated else 'Ручной'})")
        except:
            print("❌ Русский (ru) НЕ найден")

        try:
            en_transcript = transcript_list.find_transcript(['en'])
            print(f"✅ Английский (en) найден ({'Авто' if en_transcript.is_generated else 'Ручной'})")
        except:
            print("❌ Английский (en) НЕ найден")

    except Exception as e:
        print(f"❌ Ошибка при получении списка транскриптов: {e}")

if __name__ == "__main__":
    test_id = 'Xgt3AJ5dFnQ'
    if len(sys.argv) > 1:
        test_id = sys.argv[1]
    
    check_video_transcripts(test_id)
