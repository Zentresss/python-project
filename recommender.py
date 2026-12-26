
# -*- coding: utf-8 -*-
"""
Ядро рекомендательной системы.

Как это работает:
1. Тексты книг (название + жанр + описание + теги) превращаются в векторы
   с помощью TF-IDF.
2. "Портрет пользователя" — это тоже вектор: взвешенная сумма векторов
   прочитанных книг. Книги с оценкой выше 3 тянут профиль к себе,
   с оценкой ниже 3 — отталкивают (вес = (оценка - 3) / 2).
3. Рекомендации — самые близкие по косинусной близости книги,
   которые пользователь ещё не читал.
4. Холодный старт: пока оценок мало, рекомендации смешиваются с
   рейтингом сообщества; чем больше оценок, тем сильнее персонализация.
"""
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOOKS_PATH = os.path.join(BASE_DIR, "data", "books.csv")

# Теги — самый сильный смысловой сигнал, поэтому повторяем их 3 раза,
# жанр — 2 раза.
def _build_text(row):
    tags = (row["tags"] or "").replace(",", " ")
    return " ".join(
        [str(row["genre"])] * 2
        + [str(row["title"]), str(row["author"]), str(row["description"])]
        + [tags] * 3
    )


class Recommender:
    def __init__(self):
        self.df = pd.read_csv(BOOKS_PATH)
        corpus = self.df.apply(_build_text, axis=1).tolist()
        self.vectorizer = TfidfVectorizer(
            analyzer="word", lowercase=True, sublinear_tf=True
        )
        self.book_vectors = self.vectorizer.fit_transform(corpus)
        # индекс строки -> book_id, чтобы быстро находить книгу
        self.id_to_idx = {book_id: i for i, book_id in enumerate(self.df["book_id"])}
        self.max_profile_weight = 8.0  # сила персонализации (растёт с числом оценок)

    # ---------- рейтинги сообщества ----------
    def top_rated(self, n=12, genre=None):
        """Книги с самым высоким средним баллом читателей (холодный старт)."""
        df = self.df
        if genre:
            df = df[df["genre"] == genre]
        top = df.sort_values(["community_rating", "votes"], ascending=False).head(n)
        return [self.book_dict(r) for _, r in top.iterrows()]

    # ---------- векторы и профиль ----------
    def book_vector(self, book_id):
        return self.book_vectors[self.id_to_idx[book_id]]

    def user_profile(self, ratings: dict):
        """Вектор-портрет пользователя по его оценкам.

        ratings: {book_id: оценка 1..5}
        Вес = (оценка - 3) / 2: оценка 5 -> +1.0, 3 -> 0, 1 -> -1.0.
        Книги с высокой оценкой тянут профиль в свою сторону,
        с низкой — уводят от них.
        """
        rows, weights = [], []
        for book_id, rating in ratings.items():
            if book_id in self.id_to_idx and rating is not None:
                rows.append(self.id_to_idx[book_id])
                weights.append((float(rating) - 3.0) / 2.0)
        if not rows:
            return None
        vecs = self.book_vectors[rows]
        w = np.array(weights)
        profile = np.asarray((vecs.multiply(w[:, None])).sum(axis=0))
        return normalize(profile)

    def similarity_to_profile(self, profile):
        result = self.book_vectors @ profile.T
        return result.toarray().ravel() if hasattr(result, "toarray().ravel()") else np.asarray(result).ravel()

    # ---------- рекомендации ----------
    def recommend(self, ratings, statuses, n=12):
        """Персональные рекомендации.

        Смешиваем персональный score (косинусная близость к профилю)
        с рейтингом сообщества. Доля персонализации растёт с числом
        оценок: alpha = min(0.85, оценок / 12).
        """
        read_ids = {int(b) for b in statuses}
        df = self.df[~self.df["book_id"].isin(read_ids)].copy()
        if df.empty:
            return []

        popularity = df["community_rating"].to_numpy() / 5.0  # нормируем в 0..1

        profile = self.user_profile(ratings) if ratings else None
        n_rated = len(ratings or {})
        alpha = 0.0 if profile is None else min(0.85, n_rated / 12.0)

        if profile is not None and alpha > 0:
            sims_read = self.similarity_to_profile(profile)
            sims = np.array(
                [sims_read[self.id_to_idx[bid]] for bid in df["book_id"]]
            )
            # косинус может быть отрицательным для "отталкивающих" книг —
            # переводим в шкалу 0..1
            personal = (sims - sims.min()) / max(np.ptp(sims), 1e-9)
            score = alpha * personal + (1 - alpha) * popularity
        else:
            score = popularity

        df = df.assign(score=score).sort_values("score", ascending=False).head(n)
        return [self.book_dict(r, extra={"score": round(float(r.score), 3)}) for _, r in df.iterrows()]

    def similar_books(self, book_id, n=6):
        idx = self.id_to_idx[book_id]
        sims = (self.book_vectors @ self.book_vectors[idx].T).toarray().ravel()
        sims[idx] = -1  # исключаем саму книгу
        order = np.argsort(-sims)[:n]
        return [
            self.book_dict(self.df.iloc[i], extra={"similarity": round(float(sims[i]), 3)})
            for i in order
        ]

    # ---------- утилиты ----------
    def book_dict(self, row, extra=None):
        d = {
            "book_id": int(row["book_id"]),
            "title": row["title"],
            "author": row["author"],
            "genre": row["genre"],
            "age_category": row["age_category"],
            "description": row["description"],
            "year": int(row["year"]),
            "pages": int(row["pages"]),
            "tags": [t.strip() for t in str(row["tags"]).split(",") if t.strip()],
            "community_rating": float(row["community_rating"]),
            "votes": int(row["votes"]),
        }
        if extra:
            d.update(extra)
        return d

    def genres(self):
        return sorted(self.df["genre"].unique().tolist())

    def get_book(self, book_id):
        m = self.df[self.df["book_id"] == book_id]
        if m.empty:
            return None
        return self.book_dict(m.iloc[0])
