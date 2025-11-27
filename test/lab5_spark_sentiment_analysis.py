import random
from datasets import load_dataset, concatenate_datasets
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

SAMPLE_SIZE = 5000  
RANDOM_SEED = 42


def prepare_sampled_dataframe(sample_size=SAMPLE_SIZE, seed=RANDOM_SEED):

    print("[prep] Loading HuggingFace dataset 'zeroshot/twitter-financial-news-sentiment' ...")
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    splits = [ds[k] for k in ds.keys()]
    full = concatenate_datasets(splits)

    texts = list(full["text"])
    labels = list(full["label"])  

    rows = []
    for t, s in zip(texts, labels):
        if s == 1:
            continue
        mapped = -1 if s == 0 else 1  
        rows.append((t.replace("\n", " "), int(mapped)))

    total = len(rows)
    print(f"[prep] Available (after drop neutral): {total} examples")

    if sample_size is not None and sample_size < total:
        random.seed(seed)
        idx = random.sample(range(total), sample_size)
        rows = [rows[i] for i in idx]
    else:
        pass

    df = pd.DataFrame(rows, columns=["text", "sentiment"])
    print(f"[prep] Returning pandas DataFrame with {len(df)} rows")
    return df


def run_spark_pipeline(pandas_df):

    spark = SparkSession.builder.master("local[*]").appName("SentimentAnalysis").getOrCreate()
    print("[spark] SparkSession created (local[*])")

    sdf = spark.createDataFrame(pandas_df)
    sdf = sdf.select(col("text").cast("string"), col("sentiment").cast("integer"))


    sdf = sdf.withColumn("label", (col("sentiment") + 1) / 2)
    initial_count = sdf.count()
    print(f"[spark] Rows loaded = {initial_count}")

    train_df, test_df = sdf.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
    print(f"[spark] Train rows: {train_df.count()}, Test rows: {test_df.count()}")

    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    stopwordsRemover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    hashingTF = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)
    idf = IDF(inputCol="raw_features", outputCol="features")
    lr = LogisticRegression(maxIter=10, regParam=0.001, featuresCol="features", labelCol="label")

    pipeline = Pipeline(stages=[tokenizer, stopwordsRemover, hashingTF, idf, lr])

    print("[spark] Training pipeline (this may take a short while)...")
    model = pipeline.fit(train_df)
    print("[spark] Training finished.")

    predictions = model.transform(test_df)
    evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    accuracy = evaluator_acc.evaluate(predictions)
    f1 = evaluator_f1.evaluate(predictions)

    print("[spark] Evaluation results:")
    print(f"  accuracy: {accuracy:.4f}")
    print(f"  f1:       {f1:.4f}")

    print("[spark] Sample predictions (text, label, prediction):")
    predictions.select("text", "label", "prediction").show(10, truncate=120)

    spark.stop()


if __name__ == "__main__":
    pandas_df = prepare_sampled_dataframe(sample_size=SAMPLE_SIZE, seed=RANDOM_SEED)
    run_spark_pipeline(pandas_df)
