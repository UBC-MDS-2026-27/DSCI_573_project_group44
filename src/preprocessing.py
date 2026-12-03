from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def make_preprocessor(
    numeric_features,
    categorical_features,
    binary_features,
    ordinal_features,
    drop_features,
):
    """Build an unfitted preprocessor for the grouped, cleaned inputs."""
    ordinal_categories = [
        [
            "Lower secondary",
            "Secondary / secondary special",
            "Incomplete higher",
            "Higher education",
            "Academic degree",
        ],
        [1, 2, 3],
        [1, 2, 3],
    ]

    numeric_transformer = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )

    categorical_transformer = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )

    binary_transformer = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(
            drop="if_binary", handle_unknown="ignore", sparse_output=False
        ),
    )

    ordinal_transformer = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=ordinal_categories),
        StandardScaler(),
    )

    return make_column_transformer(
        (numeric_transformer, numeric_features),
        (categorical_transformer, categorical_features),
        (binary_transformer, binary_features),
        (ordinal_transformer, ordinal_features),
        ("drop", drop_features),
    )
