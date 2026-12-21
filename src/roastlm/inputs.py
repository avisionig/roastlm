"""The one place that defines what a model (teacher or student) sees of a review. Never the star rating."""


def format_input(row) -> str:
    return f"Товар: {row.get('product_name') or 'не указан'}\nОтзыв: {row['text']}"
