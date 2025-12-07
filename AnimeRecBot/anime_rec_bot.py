import pickle
import pandas as pd
import numpy as np
import re
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
import asyncio
import os
import sys
from dotenv import load_dotenv

class AnimeRecommenderBot:
    def __init__(self):
        print("Загрузка моделей и данных...")

        try:
            with open('model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            with open('features.pkl', 'rb') as f:
                self.feature_names = pickle.load(f)
            with open('genre_encoder.pkl', 'rb') as f:
                self.tfidf = pickle.load(f)
            with open('type_encoder.pkl', 'rb') as f:
                self.type_encoder = pickle.load(f)
            with open('russian_dict.pkl', 'rb') as f:
                self.russian_dict = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
        except FileNotFoundError as e:
            print(f"ОШИБКА: Не найден файл модели: {e}")
            raise

        try:
            self.details_df = pd.read_csv('details.csv', low_memory=False)
            self.recommendations_df = pd.read_csv('recommendations.csv')
        except FileNotFoundError as e:
            print(f"ОШИБКА: Не найден файл данных: {e}")
            raise

        self.title_lower_map = {}
        for idx, row in self.details_df.iterrows():
            if pd.notna(row['title']):
                self.title_lower_map[row['title'].lower()] = row

        self.genres_list = [
            'Экшен', 'Комедия', 'Драма', 'Фэнтези', 'Романтика',
            'Сёнен', 'Сёдзе', 'Научная фантастика',
            'Повседневность', 'Мистика', 'Ужасы', 'Психология'
        ]

        self.user_history = {}

        print("Бот загружен и готов к работе!")
        print(f"Загружено {len(self.details_df)} аниме")
        print(f"Доступно {len(self.genres_list)} жанров для рекомендаций")

    def translate_russian_to_english(self, russian_text):
        if not isinstance(russian_text, str):
            return russian_text

        lower_text = russian_text.lower()

        if lower_text in self.russian_dict:
            return self.russian_dict[lower_text]

        for ru, en in self.russian_dict.items():
            if ru in lower_text or lower_text in ru:
                return en

        return russian_text

    def find_anime_by_title(self, russian_title):
        english_title = self.translate_russian_to_english(russian_title)
        lower_english = english_title.lower()

        if lower_english in self.title_lower_map:
            return self.title_lower_map[lower_english]

        for title_lower, anime_data in self.title_lower_map.items():
            if lower_english in title_lower or title_lower in lower_english:
                return anime_data

        if english_title.lower() in [v.lower() for v in self.russian_dict.values()]:
            genre_anime = self.details_df[
                self.details_df['genres'].str.contains(english_title, case=False, na=False)
            ]
            if not genre_anime.empty:
                return genre_anime.iloc[0]

        return None

    def prepare_features(self, anime_id):
        anime_data = self.details_df[self.details_df['mal_id'] == anime_id]
        if anime_data.empty:
            return None

        anime_data = anime_data.iloc[0]
        genre_vec = self.tfidf.transform([anime_data['genres']])
        try:
            type_encoded = self.type_encoder.transform([anime_data['type']])[0]
        except:
            type_encoded = 0

        score = anime_data.get('score', 0)
        members = anime_data.get('members', 0)
        score_norm, members_norm = self.scaler.transform([[score, members]])[0]

        features = {
            'type_encoded': type_encoded,
            'score_norm': score_norm,
            'members_norm': members_norm
        }

        for i in range(genre_vec.shape[1]):
            features[f'genre_{i}'] = genre_vec[0, i]

        features_df = pd.DataFrame([features])

        for col in self.feature_names:
            if col not in features_df.columns:
                features_df[col] = 0

        return features_df[self.feature_names]

    def get_recommendations_by_title(self, liked_titles, top_n=5):
        all_predictions = []
        found_titles = []

        for title in liked_titles:
            anime = self.find_anime_by_title(title)
            if anime is None:
                continue

            found_titles.append(anime['title'])
            recs = self.recommendations_df[
                self.recommendations_df['mal_id'] == anime['mal_id']
                ]['recommendation_mal_id'].unique()

            for rec_id in recs[:30]:
                features = self.prepare_features(rec_id)
                if features is None:
                    continue

                try:
                    proba = self.model.predict_proba(features)[0, 1]
                except:
                    continue

                anime_info = self.details_df[self.details_df['mal_id'] == rec_id]
                if not anime_info.empty:
                    anime_info = anime_info.iloc[0]

                    all_predictions.append({
                        'mal_id': rec_id,
                        'title': anime_info['title'],
                        'score': anime_info.get('score', 0),
                        'genres': anime_info.get('genres', ''),
                        'type': anime_info.get('type', ''),
                        'probability': proba,
                        'source_anime': anime['title']
                    })

        if not all_predictions:
            return None, found_titles

        unique_predictions = {}
        for pred in all_predictions:
            if pred['mal_id'] not in unique_predictions:
                unique_predictions[pred['mal_id']] = pred
            else:
                unique_predictions[pred['mal_id']]['probability'] = max(
                    unique_predictions[pred['mal_id']]['probability'],
                    pred['probability']
                )

        sorted_predictions = sorted(unique_predictions.values(),
                                    key=lambda x: x['probability'],
                                    reverse=True)

        return sorted_predictions[:top_n], found_titles

    def get_recommendations_by_genre(self, genres, top_n=5):
        english_genres = [self.translate_russian_to_english(g) for g in genres]
        mask = pd.Series(False, index=self.details_df.index)
        for genre in english_genres:
            mask = mask | self.details_df['genres'].str.contains(genre, case=False, na=False)

        genre_anime = self.details_df[mask]

        if genre_anime.empty:
            return None

        sample_size = min(50, len(genre_anime))
        sampled_anime = genre_anime.sample(sample_size, random_state=42)

        predictions = []
        for _, anime in sampled_anime.iterrows():
            predictions.append({
                'mal_id': anime['mal_id'],
                'title': anime['title'],
                'score': anime.get('score', 0),
                'genres': anime.get('genres', ''),
                'type': anime.get('type', ''),
                'probability': 0.7,
                'source_anime': f"Жанр: {', '.join(genres)}"
            })

        predictions.sort(key=lambda x: x['score'], reverse=True)

        return predictions[:top_n]

    def get_popular_recommendations(self, top_n=5):
        popular_anime = self.details_df.sort_values('members', ascending=False).head(top_n * 2)

        predictions = []
        for _, row in popular_anime.iterrows():
            predictions.append({
                'mal_id': row['mal_id'],
                'title': row['title'],
                'score': row.get('score', 0),
                'genres': row.get('genres', ''),
                'type': row.get('type', ''),
                'probability': 0.8,
                'source_anime': 'Популярные'
            })

        np.random.shuffle(predictions)

        return predictions[:top_n]

    def format_recommendation(self, rec, index):
        genres = rec['genres']
        if isinstance(genres, list):
            genres = ', '.join(genres[:3])
        elif isinstance(genres, str):
            genres = genres[:50]

        score = rec['score'] if pd.notna(rec['score']) else 'Н/Д'

        return (
            f"{index}. {rec['title']}\n"
            f"   ⭐ Рейтинг: {score}/10\n"
            f"   🎎 Жанры: {genres}\n"
            f"   📺 Тип: {rec['type']}\n"
            f"   💫 Вероятность: {rec['probability']:.1%}\n"
        )

    def is_genre_available(self, genre_name):
        english_genre = self.translate_russian_to_english(genre_name)
        mask = self.details_df['genres'].str.contains(english_genre, case=False, na=False)
        return mask.any()

    def get_anime_by_genre(self, genre_name, limit=5):
        english_genre = self.translate_russian_to_english(genre_name)
        mask = self.details_df['genres'].str.contains(english_genre, case=False, na=False)
        genre_anime = self.details_df[mask]

        if genre_anime.empty:
            return []

        return genre_anime.head(limit).to_dict('records')

recommender = AnimeRecommenderBot()

def get_user_keyboard():
    keyboard = [
        [
            KeyboardButton("🏠 Главная"),
            KeyboardButton("💥 Старт")
        ],
        [
            KeyboardButton("❓ Помощь"),
            KeyboardButton("🗑️ Очистить")
        ]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    if user_id not in recommender.user_history:
        recommender.user_history[user_id] = []

    user_keyboard = get_user_keyboard()

    inline_keyboard = [
        [
            InlineKeyboardButton("🎬 Помощь", callback_data='help'),
            InlineKeyboardButton("🔥 Популярные", callback_data='popular')
        ],
        [
            InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
            InlineKeyboardButton("📋 История", callback_data='history')
        ],
        [
            InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
            InlineKeyboardButton("🏠 Главная", callback_data='back')
        ]
    ]

    reply_markup = InlineKeyboardMarkup(inline_keyboard)

    welcome_text = (
        "🎌 *Добро пожаловать в аниме-рекомендатор!* 🎌\n\n"
        "Я помогу найти новые аниме на основе твоих предпочтений.\n\n"
        "*Как использовать:*\n"
        "• Используй клавиатуру снизу для быстрого доступа\n"
        "• Введи название любимого аниме\n"
        "• Введи жанры через запятую\n"
        "• Используй кнопки ниже для дополнительных функций\n\n"
        "*Примеры:*\n"
        "`Наруто` или `Экшен, Фэнтези`\n\n"
        "*Клавиатура снизу всегда с тобой!*"
    )

    await update.message.reply_text(welcome_text, reply_markup=user_keyboard)
    await update.message.reply_text("Выберите действие:", reply_markup=reply_markup, parse_mode='Markdown')


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    help_text = (
        "📚 *Как пользоваться ботом:*\n\n"
        "1. *По названию аниме*\n"
        "   Просто введите название любимого аниме\n"
        "   Пример: `Наруто`, `Атака титанов`\n\n"
        "2. *По жанрам*\n"
        "   Введите жанры через запятую\n"
        "   Пример: `Экшен, Фэнтези, Сёнен`\n\n"
        "3. *Несколько аниме*\n"
        "   Введите несколько названий через запятую\n"
        "   Пример: `Наруто, Атака Титанов`\n\n"
        "4. *Клавиатура (внизу экрана)*\n"
        "   • 🏠 Главная - вернуться на главную\n"
        "   • 💥 Старт - перезапустить бота\n"
        "   • ❓ Помощь - показать это сообщение\n"
        "   • 🗑️ Очистить - очистить историю\n\n"
        "5. *Встроенные кнопки*\n"
        "   • Помощь - это сообщение\n"
        "   • Популярные аниме - топ рекомендаций\n"
        "   • Жанры - выбор жанра для рекомендаций\n"
        "   • История - ваши предыдущие запросы\n"
        "   • Очистить - удалить историю запросов\n"
        "   • Главное меню - вернуться на главную\n\n"
        "*Для ввода доступны жанры:*\n"
        "Экшен, Приключения, Комедия, Драма, Фэнтези, Романтика, "
        "Сёнен, Сёдзе, Научная фантастика, Повседневность, Мистика, Ужасы, Психология"
    )

    user_keyboard = get_user_keyboard()

    inline_keyboard = [
        [
            InlineKeyboardButton("❓ Помощь", callback_data='help'),
            InlineKeyboardButton("🔥 Популярные", callback_data='popular')
        ],
        [
            InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
            InlineKeyboardButton("📋 История", callback_data='history')
        ],
        [
            InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
            InlineKeyboardButton("🏠 Главная", callback_data='back')
        ]
    ]
    reply_markup = InlineKeyboardMarkup(inline_keyboard)

    if update.callback_query:
        await update.callback_query.message.reply_text(help_text, parse_mode='Markdown', reply_markup=reply_markup)
    else:
        await update.message.reply_text(help_text, parse_mode='Markdown', reply_markup=user_keyboard)
        await update.message.reply_text("Дополнительные функции:", reply_markup=reply_markup)


async def test_genre_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        test_genres = ['Экшен', 'Комедия', 'Фэнтези', 'Приключения', 'Драма']

        response = "<b>Тест распознавания жанров:</b>\n\n"

        for genre in test_genres:
            is_available = recommender.is_genre_available(genre)
            response += f"• '{genre}' - доступен: <b>{'Да' if is_available else 'Нет'}</b>\n"

            if is_available:
                anime_list = recommender.get_anime_by_genre(genre, limit=2)
                response += f"  Найдено аниме: {len(anime_list)}\n"
                if anime_list:
                    titles = [anime['title'][:20] + '...' if len(anime['title']) > 20 else anime['title']
                              for anime in anime_list[:2]]
                    response += f"  Примеры: {', '.join(titles)}\n"
            response += "\n"

        response += "<b>🎎 Рекомендуемые жанры для запросов:</b>\n"
        response += "• Экшен, Комедия, Фэнтези, Спорт\n"
        response += "• Драма, Романтика, Научная фантастика\n"
        response += "• Сверхъестественное, Ужасы, Мистика"

        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("❓ Помощь", callback_data='help'),
                InlineKeyboardButton("🔥 Популярные", callback_data='popular')
            ],
            [
                InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
                InlineKeyboardButton("📋 История", callback_data='history')
            ],
            [
                InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
                InlineKeyboardButton("🏠 Главная", callback_data='back')
            ]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await update.message.reply_text(response, reply_markup=user_keyboard, parse_mode='HTML')
        await update.message.reply_text("Дополнительные функции:", reply_markup=reply_markup)

    except Exception as e:
        error_msg = f"❌ Ошибка теста: {str(e)}"

        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("❓ Помощь", callback_data='help'),
                InlineKeyboardButton("🔥 Популярные", callback_data='popular')
            ],
            [
                InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
                InlineKeyboardButton("📋 История", callback_data='history')
            ],
            [
                InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
                InlineKeyboardButton("🏠 Главная", callback_data='back')
            ]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await update.message.reply_text(error_msg, reply_markup=user_keyboard)
        await update.message.reply_text("Дополнительные функции:", reply_markup=reply_markup)


async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    user_id = update.effective_user.id

    if query.data == 'help':
        await help_command(update, context)

    elif query.data == 'popular':
        await query.message.reply_text("🔍 *Ищу популярные аниме...*", parse_mode='Markdown')
        recommendations = recommender.get_popular_recommendations(5)

        if recommendations:
            response = "🔥 *Топ популярных аниме:*\n\n"
            for i, rec in enumerate(recommendations, 1):
                response += recommender.format_recommendation(rec, i) + "\n"

            recommender.user_history[user_id].append({
                'type': 'popular',
                'query': 'Популярные',
                'results': [r['title'] for r in recommendations[:3]]
            })
        else:
            response = "❌ *Не удалось найти популярные аниме*"

        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("🎬 Еще", callback_data='popular'),
                InlineKeyboardButton("🎎 По жанрам", callback_data='genres')
            ],
            [InlineKeyboardButton("🏠 Главная", callback_data='back')]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await query.message.reply_text(response, reply_markup=user_keyboard, parse_mode='Markdown')
        await query.message.reply_text("Что дальше?", reply_markup=reply_markup)

    elif query.data == 'genres':
        genres = recommender.genres_list
        keyboard = []

        for i in range(0, len(genres), 2):
            row = []
            if i < len(genres):
                row.append(InlineKeyboardButton(genres[i], callback_data=f'genre_{genres[i]}'))
            if i + 1 < len(genres):
                row.append(InlineKeyboardButton(genres[i + 1], callback_data=f'genre_{genres[i + 1]}'))
            if row:
                keyboard.append(row)

        keyboard.append([InlineKeyboardButton("🏠 Вернуться на главную", callback_data='back')])

        reply_markup = InlineKeyboardMarkup(keyboard)
        await query.message.reply_text(
            "🎎*Выберите жанр для рекомендаций:*",
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )

    elif query.data.startswith('genre_'):
        genre = query.data.replace('genre_', '')
        await query.message.reply_text(f"🔍 *Ищу аниме в жанре '{genre}'...*", parse_mode='Markdown')

        recommendations = recommender.get_recommendations_by_genre([genre], 5)

        if recommendations:
            response = f"🎎*Рекомендации по жанру '{genre}':*\n\n"
            for i, rec in enumerate(recommendations, 1):
                response += recommender.format_recommendation(rec, i) + "\n"

            recommender.user_history[user_id].append({
                'type': 'genre',
                'query': genre,
                'results': [r['title'] for r in recommendations[:3]]
            })
        else:
            response = f"❌ *Не найдено аниме в жанре '{genre}'*"

        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("🎎Другие жанры", callback_data='genres'),
                InlineKeyboardButton("🔥 Популярные", callback_data='popular')
            ],
            [InlineKeyboardButton("🏠 Главная", callback_data='back')]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await query.message.reply_text(response, reply_markup=user_keyboard, parse_mode='Markdown')
        await query.message.reply_text("Что дальше?", reply_markup=reply_markup)

    elif query.data == 'clear':
        if user_id in recommender.user_history:
            recommender.user_history[user_id] = []
            user_keyboard = get_user_keyboard()

            inline_keyboard = [
                [
                    InlineKeyboardButton("📋 История", callback_data='history'),
                    InlineKeyboardButton("❓ Помощь", callback_data='help')
                ],
                [InlineKeyboardButton("🏠 Главная", callback_data='back')]
            ]
            reply_markup = InlineKeyboardMarkup(inline_keyboard)

            await query.message.reply_text("🗑️ *История очищена!*", reply_markup=user_keyboard, parse_mode='Markdown')
            await query.message.reply_text("Что дальше?", reply_markup=reply_markup)
        else:
            user_keyboard = get_user_keyboard()

            inline_keyboard = [[InlineKeyboardButton("🏠 Главная", callback_data='back')]]
            reply_markup = InlineKeyboardMarkup(inline_keyboard)

            await query.message.reply_text("📝 *У вас еще нет истории запросов*", reply_markup=user_keyboard,
                                           parse_mode='Markdown')
            await query.message.reply_text("Что дальше?", reply_markup=reply_markup)

    elif query.data == 'history':
        if user_id in recommender.user_history and recommender.user_history[user_id]:
            history = recommender.user_history[user_id][-5:]  # Последние 5 запросов
            response = "📋 *Ваша история запросов:*\n\n"

            for i, item in enumerate(reversed(history), 1):
                response += f"*{i}. {item['type'].title()}:* {item['query']}\n"
                if item['results']:
                    response += f"   📌 *Рекомендации:* {', '.join(item['results'][:2])}\n"
                response += "\n"
        else:
            response = "📝 *У вас еще нет истории запросов*"

        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
                InlineKeyboardButton("❓ Помощь", callback_data='help')
            ],
            [InlineKeyboardButton("🏠 Главная", callback_data='back')]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await query.message.reply_text(response, reply_markup=user_keyboard, parse_mode='Markdown')
        await query.message.reply_text("Что дальше?", reply_markup=reply_markup)

    elif query.data == 'back':
        user_keyboard = get_user_keyboard()

        inline_keyboard = [
            [
                InlineKeyboardButton("❓ Помощь", callback_data='help'),
                InlineKeyboardButton("🔥 Популярные", callback_data='popular')
            ],
            [
                InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
                InlineKeyboardButton("📋 История", callback_data='history')
            ],
            [
                InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
                InlineKeyboardButton("🏠 Главная", callback_data='back')
            ]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await query.message.reply_text(
            "🏠 *Главное меню*\n\n"
            "Выберите действие или введите:\n"
            "• Название аниме (например: 'Наруто')\n"
            "• Жанры через запятую (например: 'Экшен, Фэнтези')",
            reply_markup=user_keyboard,
            parse_mode='Markdown'
        )
        await query.message.reply_text("Дополнительные функции:", reply_markup=reply_markup)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_input = update.message.text.strip()
    user_id = update.effective_user.id

    if user_input == "🏠 Главная":
        await start_command(update, context)
        return
    elif user_input == "💥 Старт":
        user_keyboard = get_user_keyboard()
        await update.message.reply_text("Перезапускаю бота...", reply_markup=user_keyboard)
        await start_command(update, context)
        return
    elif user_input == "❓ Помощь":
        await help_command(update, context)
        return
    elif user_input == "🗑️ Очистить":
        if user_id in recommender.user_history:
            recommender.user_history[user_id] = []
            user_keyboard = get_user_keyboard()
            await update.message.reply_text("🗑️ История очищена!", reply_markup=user_keyboard)
        else:
            user_keyboard = get_user_keyboard()
            await update.message.reply_text("📝 У вас еще нет истории запросов", reply_markup=user_keyboard)
        return

    if user_id not in recommender.user_history:
        recommender.user_history[user_id] = []

    await update.message.reply_text("🔍 *Анализирую ваш запрос...*", parse_mode='Markdown')

    items = [item.strip() for item in user_input.split(',')]

    genre_items = []
    anime_items = []
    not_found_items = []
    found_anime_items = []

    for item in items:
        if item.capitalize() in recommender.genres_list:
            genre_items.append(item)
        else:
            anime = recommender.find_anime_by_title(item)
            if anime is not None:
                anime_items.append(item)
                found_anime_items.append(anime['title'])
            else:
                not_found_items.append(item)

    if not genre_items and not anime_items:
        response = (
            f"❌ *Ничего не найдено!*\n\n"
            f"Я не смог найти ни одного аниме или жанра в вашем запросе:\n"
            f"`{user_input}`\n\n"
            f"*Возможные причины:*\n"
            f"1. Опечатка в названии\n"
            f"2. Аниме нет в моей базе данных\n"
            f"3. Неправильный формат жанра\n\n"
            f"*Попробуйте:*\n"
            f"• Проверить написание\n"
            f"• Использовать популярные названия (Наруто, Атака титанов)\n"
            f"• Ввести популярные жанры (Экшен, Фэнтези, Комедия)\n\n"
            f"*Вот популярные аниме, которые могут вам понравиться:*\n"
        )

        popular_anime = recommender.get_popular_recommendations(3)

        if popular_anime:
            response += "\n"
            for i, rec in enumerate(popular_anime, 1):
                response += recommender.format_recommendation(rec, i)

        recommender.user_history[user_id].append({
            'type': 'not_found',
            'query': user_input,
            'results': ['Популярные аниме (ничего не найдено)']
        })

        user_keyboard = get_user_keyboard()
        await update.message.reply_text(response, reply_markup=user_keyboard, parse_mode='Markdown')

        inline_keyboard = [
            [
                InlineKeyboardButton("❓ Помощь", callback_data='help'),
                InlineKeyboardButton("🔥 Популярные", callback_data='popular')
            ],
            [
                InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
                InlineKeyboardButton("📋 История", callback_data='history')
            ],
            [
                InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
                InlineKeyboardButton("🏠 Главная", callback_data='back')
            ]
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard)

        await update.message.reply_text(
            "*Что дальше?*",
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )
        return

    if not_found_items:
        warning_msg = (
            f"⚠️ *Внимание:*\n\n"
            f"*Найдено:*\n"
            f"• Аниме: `{', '.join(anime_items) if anime_items else 'нет'}`\n"
            f"• Жанры: `{', '.join(genre_items) if genre_items else 'нет'}`\n\n"
            f"*Не найдено:* `{', '.join(not_found_items)}`\n\n"
            f"Рекомендации будут основаны только на найденных элементах."
        )
        user_keyboard = get_user_keyboard()
        await update.message.reply_text(warning_msg, reply_markup=user_keyboard, parse_mode='Markdown')

    recommendations = None
    is_popular_fallback = False

    if genre_items:
        recommendations = recommender.get_recommendations_by_genre(genre_items, 5)
        query_type = 'genre'
        if recommendations is None:
            is_popular_fallback = True
            recommendations = recommender.get_popular_recommendations(5)
    else:
        recommendations, found_titles = recommender.get_recommendations_by_title(anime_items, 5)
        query_type = 'title'
        if recommendations is None:
            is_popular_fallback = True
            recommendations = recommender.get_popular_recommendations(5)

    if is_popular_fallback:
        response = (
            f"❌ *По вашему запросу не найдено подходящих рекомендаций*\n\n"
            f"*Запрос:* `{user_input}`\n\n"
            f"*Что найдено:*\n"
            f"• Аниме: `{', '.join(anime_items) if anime_items else 'нет'}`\n"
            f"• Жанры: `{', '.join(genre_items) if genre_items else 'нет'}`\n\n"
            f"*Вот популярные аниме, которые могут вам понравиться:*\n\n"
        )

        for i, rec in enumerate(recommendations, 1):
            response += recommender.format_recommendation(rec, i)

        query_type = 'popular_fallback'
    else:
        if genre_items:
            response = f"🎎 *Рекомендации по жанрам '{', '.join(genre_items)}':*\n\n"
        else:
            response = f"🎌 *Рекомендации на основе '{', '.join(anime_items)}':*\n\n"

        for i, rec in enumerate(recommendations, 1):
            response += recommender.format_recommendation(rec, i)

    recommender.user_history[user_id].append({
        'type': query_type,
        'query': user_input,
        'found_anime': anime_items,
        'found_genres': genre_items,
        'not_found': not_found_items,
        'results': [r['title'] for r in recommendations[:3]],
        'is_popular_fallback': is_popular_fallback
    })

    user_keyboard = get_user_keyboard()
    await update.message.reply_text(response, reply_markup=user_keyboard, parse_mode='Markdown')

    inline_keyboard = [
        [
            InlineKeyboardButton("❓ Помощь", callback_data='help'),
            InlineKeyboardButton("🔥 Популярные", callback_data='popular')
        ],
        [
            InlineKeyboardButton("🎎 Жанры", callback_data='genres'),
            InlineKeyboardButton("📋 История", callback_data='history')
        ],
        [
            InlineKeyboardButton("🗑️ Очистить", callback_data='clear'),
            InlineKeyboardButton("🏠 Главная", callback_data='back')
        ]
    ]
    reply_markup = InlineKeyboardMarkup(inline_keyboard)

    await update.message.reply_text(
        "*Что дальше?*",
        reply_markup=reply_markup,
        parse_mode='Markdown'
    )


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    print(f"❌ Ошибка: {context.error}")
    if update and update.message:
        user_keyboard = get_user_keyboard()
        await update.message.reply_text(
            "❌ Произошла ошибка. Пожалуйста, попробуйте еще раз или используйте /help",
            reply_markup=user_keyboard
        )
    else:
        print("Не удалось отправить сообщение об ошибке пользователю")


def setup_environment():
    load_dotenv()

    token = os.getenv('TELEGRAM_TOKEN')

    if not token:
        token = input("\nВведите токен бота: ").strip()

        with open('.env', 'w', encoding='utf-8') as f:
            f.write(f"TELEGRAM_TOKEN={token}\n")

        print("Токен сохранен в файл .env")

    if not token or ':' not in token:
        print("\nОШИБКА: Некорректный токен!")
        print("Токен должен быть в формате: 1234567890:ABCdefGHIjklMnOpQRsTuvwxyz")
        print("Получите правильный токен у @BotFather")

        if os.path.exists('.env'):
            os.remove('.env')

        sys.exit(1)

    print(f"Токен получен: {token[:10]}...")
    return token

def main():
    TOKEN = setup_environment()

    print("\nЗапуск бота...")

    try:
        application = Application.builder().token(TOKEN).build()

        application.add_handler(CommandHandler("start", start_command))
        application.add_handler(CommandHandler("help", help_command))
        application.add_handler(CommandHandler("test_genre", test_genre_command))
        application.add_handler(CallbackQueryHandler(button_handler))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
        application.add_error_handler(error_handler)

        print("Бот успешно запущен!")
        print("Для остановки Ctrl+C")

        application.run_polling(allowed_updates=Update.ALL_TYPES)

    except Exception as e:
        print(f"\nКритическая ошибка при запуске: {e}")
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nБот остановлен")
    except Exception as e:
        print(f"\nНепредвиденная ошибка: {e}")