from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
import json

from pydantic import ValidationError
from rich import print
from rich.traceback import install
from tqdm import tqdm
from .lexical import BM25, Tokens

from .chunker import Chunker
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    AnsweredQuestion
)
from .errors import (
    MaxChunkSizeError,
    EvaluationError,
    Patherror,
    ModelError,
    EmptyData
)


if TYPE_CHECKING:
    from .LLM import llm_model

install()


class RAG:
    """Coordinate chunking, retrieval, evaluation, and answer generation."""
    def __init__(self) -> None:
        """Initialize the RAG pipeline and its indexes."""
        self.raw_path = Path("data/raw")
        if not self.raw_path.is_dir():
            raise Patherror(
                "there is no raw data folder"
                " make directory in data folder"
                "\n called raw and past all your python"
                " and markdown files"
            )
        self.processed_path = Path("data/processed")
        self.cache = self.processed_path / "cache/cache.json"
        if not self.processed_path.exists():
            self.processed_path.mkdir(parents=True, exist_ok=True)
        self.chunker = Chunker(self.processed_path)
        self.lexical = BM25(self.processed_path, self.chunker.save_path)
        self.is_semantic_loaded = False

    def _is_full_indexing(self, max_chunk_size: int) -> bool | None:
        """Return whether a full index must be built."""
        if self.lexical.save_path.is_dir():
            raise Patherror("lexical save path is a directory")
        if self.chunker.save_path.is_dir():
            raise Patherror("chunk save path is a directory")
        lexical_files = not self.lexical.save_path.exists()
        semantic_files = not self.semantic.is_save_path()
        chunker_files = not self.chunker.save_path.exists()
        same_chunk_size = not self.chunker._is_same_chunks_size(max_chunk_size)
        if lexical_files or semantic_files or chunker_files or same_chunk_size:
            return True
        return False

    def load_cache(self) -> dict[str, Any]:
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        if not self.cache.exists():
            return {}
        data = cast(
            dict[str, Any],
            Tokens._load_json_file(self.cache)
        )
        return data

    def index(self, max_chunk_size: int = 2000) -> None:
        """Build a new index or update the existing one."""
        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            raise MaxChunkSizeError(
                "max_chunk_size should"
                f" be an integer got '{max_chunk_size}'"
            )
        if not 200 <= max_chunk_size <= 2000:
            raise MaxChunkSizeError(
                "max_chunk_size should be between 200 and 2000"
            )

        from .semantic import VectorDb
        self.semantic = VectorDb(
            self.processed_path, self.chunker.save_path
        )

        if self._is_full_indexing(max_chunk_size):
            self.chunker.chunk(self.raw_path, max_chunk_size)
            self.lexical.index()
            self.semantic.index()
        else:
            edited = self.chunker.re_chunk(
                self.raw_path, max_chunk_size=max_chunk_size
            )
            if len(edited[1]) > 0:
                self.lexical.re_index(edited)
                self.semantic.re_index(edited)

    def _rrf(
            self,
            results: list[list[int]],
            k: int = 60
    ) -> list[tuple[int, float]]:
        """Combine ranked results using reciprocal rank fusion."""
        scores: dict[int, float] = {}

        for result_list in results:
            for rank, doc_id in enumerate(result_list, start=1):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

        return sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

    @lru_cache
    def _get_chunks(self) -> list[MinimalSource]:
        """Load all saved chunks as source models."""
        try:
            chunks = cast(
                list[dict[str, Any]],
                Tokens._load_json_file(self.chunker.save_path)
            )
            return [
                MinimalSource(**data)
                for data in chunks
            ]
        except ValidationError:
            raise ValueError(
                "some of the chunks done have valid"
                " MinimalSource structer"
            )

    def search(
            self,
            query: str,
            k: int = 10
    ) -> MinimalSearchResults:
        """Search indexed files and return the best sources."""
        query = str(query)
        if not query.strip():
            raise EmptyData("the query is an empty string")
        if k <= 0:
            raise ValueError("the top k should be positive number")
        try:
            k = int(k)
        except ValueError:
            raise ValueError("the top k should be positive number")
        if not self.is_semantic_loaded:
            self._load_semantic()

        chunks: list[MinimalSource] = self._get_chunks()
        if not self.lexical.loaded:
            self.lexical.load()
        if not self.semantic._is_loaded:
            self.semantic.load()
        lexical_results = self.lexical.search(query, k)
        semantic_results = self.semantic.search(query, k)
        final_result = [
            data[0]
            for data in self._rrf([lexical_results, semantic_results])
        ][:k]
        minimal_source_list: list[MinimalSource] = []
        for idx in final_result:
            minimal_source_list.append(chunks[idx])
        return MinimalSearchResults(
            question=query, retrieved_sources=minimal_source_list
        )

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> None:
        """Search every question in a dataset and save the results."""
        self.is_semantic_loaded = self._load_semantic()
        save_directory_path: Path = Path(save_directory)
        _dataset_path = Path(dataset_path)
        if not _dataset_path.exists():
            raise Patherror(
                "dataset you are providing:"
                f" {_dataset_path} dose not exist"
                )
        if _dataset_path.is_dir():
            raise Patherror(
                "dataset path you provided is a directory"
            )
        if save_directory_path.is_file():
            raise Patherror(
                "the save dir you provided is an existing"
                " file"
            )
        try:
            dataset = Tokens._load_json_file(_dataset_path)
            rag_dataset = RagDataset.model_validate(dataset)
        except ValidationError:
            raise ValueError(
                f"the {_dataset_path} if not valid"
                " RagDataset structer"
            )

        result: list[MinimalSearchResults] = []
        for Unansweredquestion in tqdm(
            rag_dataset.rag_questions,
            desc="Processing data set",
            colour="#0250f7",
            ascii=" ▒",
        ):
            r = self.search(Unansweredquestion.question, k)
            r.question_id = Unansweredquestion.question_id
            result += [r]
        student_search = StudentSearchResults(k=k, search_results=result)
        if not save_directory_path.exists():
            save_directory_path.mkdir(parents=True, exist_ok=True)
        save_result = save_directory_path / _dataset_path.name
        try:
            with open(save_result, "w") as file:
                json.dump(
                    student_search.model_dump(mode="json"),
                    file,
                    indent=4,
                )
        except Exception:
            raise Patherror("could not save search results")
        print("don searching the dataset")
        print(f"result are saved in {save_result}")

    @lru_cache
    def model(self) -> "llm_model":
        """Create and cache the language model."""
        from .LLM import llm_model

        return llm_model()

    def answer(self, query: str, k: int = 10) -> MinimalAnswer:
        """Generate an answer using search results as context."""
        query = str(query)
        if not query.strip():
            raise EmptyData("the query is an empty string")
        if k <= 0:
            raise ValueError("the top k should be positive number")
        try:
            k = int(k)
        except ValueError:
            raise ValueError("the top k should be positive number")
        cache = self.load_cache()
        key = f"{query.strip().lower()}-k={k}"
        if key in cache:
            try:
                cache_result = MinimalAnswer.model_validate(cache[key])
            except ValidationError:
                raise ValueError(
                    "the cached question:"
                    f" {key[0]} has corrupted data"
                )
            return cache_result
        model = self.model()
        minimal_source: MinimalSearchResults = self.search(query, k)
        context = ""
        for source in minimal_source.retrieved_sources:
            file = Path(source.file_path)
            if not file.is_file():
                continue
            try:
                file_text = file.read_text()
                source_text = file_text[
                    source.first_character_index:source.last_character_index
                ]
            except BaseException:
                raise ValueError(
                    "some files for"
                    f" {minimal_source.question_id} sources"
                    " are corrapt or they are binary files"
                )
            context += f"- {source_text}\n"
        answer = model.Generate_answer(query, context)
        result: MinimalAnswer = MinimalAnswer(
            question_id=minimal_source.question_id,
            question=minimal_source.question,
            retrieved_sources=minimal_source.retrieved_sources,
            answer=answer
        )
        cache[key] = result.model_dump(mode="json")

        with open(self.cache, "w") as f:
            json.dump(cache, f)
        try:
            pass
        except BaseException:
            raise ValueError(
                " corrupted cache file"
                f" {self.cache}"
            )
        return result

    def _answer(
        self,
        question_id: str,
        query: str,
        minimal_source: list[MinimalSource],
        model: "llm_model",
    ) -> MinimalAnswer:
        """Generate a modeled answer for one question."""
        context = ""
        for source in minimal_source:
            file = Path(source.file_path)
            if not file.is_file():
                continue
            try:
                file_text = file.read_text()
                source_text = file_text[
                    source.first_character_index:source.last_character_index
                ]
                context += f"- {source_text}\n"
            except BaseException:
                raise ValueError(
                    f"some files for {question_id} sources"
                    " are corrapt or they are binary files"
                )
        answer = model.Generate_answer(query, context)

        return MinimalAnswer(
            question_id=question_id,
            question=query,
            retrieved_sources=minimal_source,
            answer=answer,
        )

    @lru_cache
    def _load_semantic(self) -> bool:
        """Create and cache the semantic index object."""
        from .semantic import VectorDb

        self.semantic = VectorDb(self.processed_path, self.chunker.save_path)
        self.semantic._load_model()
        return True

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Answer saved search results and write the answers."""
        model = self.model()
        search_results_file = Path(student_search_results_path)
        data = Tokens._load_json_file(search_results_file)
        try:
            student_search_result = StudentSearchResults.model_validate(data)
        except ValidationError:
            raise ValueError(
                f"the {search_results_file.name} is not "
                f"a valid StudentSearchResults data"
            )
        k = student_search_result.k
        results = []
        cache = self.load_cache()
        for Unanswerd_question in tqdm(
            student_search_result.search_results,
            desc="answering data set",
            colour="#0250f7",
            ascii=" ▒",
        ):
            key = f"{Unanswerd_question.question.strip().lower()}?-k={k}"
            if key in cache:
                try:
                    answer = MinimalAnswer.model_validate(cache[key])
                    results.append(answer)
                except ValidationError:
                    raise ValueError(
                        " one of the question:"
                        f" {key[0]} has corrupted MinimalAnswer data"
                        " try to remove the cache and try again"
                    )
                continue

            question_answer = self._answer(
                Unanswerd_question.question_id,
                Unanswerd_question.question,
                Unanswerd_question.retrieved_sources,
                model,
            )
            results.append(question_answer)
            cache[key] = question_answer.model_dump(mode="json")
        student_answer_resutl = StudentSearchResultsAndAnswer(
            search_results=results, k=k
        )
        _save_directory = Path(save_directory)
        if not _save_directory.exists():
            _save_directory.mkdir(parents=True, exist_ok=True)
        save_result = _save_directory / search_results_file.name

        try:
            with open(self.cache, "w") as file:
                json.dump(cache, file)
        except BaseException:
            raise ValueError(
                " corrupted cache file"
                f" {self.cache}"
            )

        try:
            with open(save_result, "w") as file:
                json.dump(
                    student_answer_resutl.model_dump(mode="json"),
                    file,
                    indent=4,
                )
        except Exception:
            raise Patherror("could not save answered search results")
        print("done answering dataset")
        print(f"result are saved in: {save_result}")

    def load_evaluation_models(
        self,
        _dataset_path: Path,
        _student_search_results_path: Path,
    ) -> tuple[RagDataset, StudentSearchResults]:
        """Load and validate the dataset and search result models."""
        try:
            dataset = RagDataset.model_validate_json(_dataset_path.read_text())
        except ValidationError:
            raise ModelError(
                f"{_dataset_path.name} is not valid RagDaraset model"
            )
        except BaseException:
            raise ValueError(
                f"cant open {_dataset_path.name} and read it"
            )
        try:
            student_search_results = StudentSearchResults.model_validate_json(
                _student_search_results_path.read_text()
            )
        except ValidationError:
            raise ModelError(
                f"{_student_search_results_path.name}"
                " is not valid StudentSearchResults model"
            )
        except BaseException:
            raise ValueError(
                f"cant open {_student_search_results_path.name}"
                " and read it"
            )
        return dataset, student_search_results

    def evaluate(
            self,
            student_search_results_path: str,
            dataset_path: str
    ) -> None:
        """Calculate recall for saved search results."""
        _student_search_results_path = Path(student_search_results_path)
        _dataset_path = Path(dataset_path)
        for file in [_student_search_results_path, _dataset_path]:
            if not file.exists():
                raise Patherror(
                    f"{file.name} dose not exist"
                )
            if file.is_dir():
                raise Patherror(
                    f"{file.name} is a directory"
                )

        questions_map: dict[str, list[MinimalSource]] = {}

        dataset, student_search_results = self.load_evaluation_models(
            _dataset_path,
            _student_search_results_path
        )
        original_questions = {
            question.question_id for question in dataset.rag_questions
        }

        for data in student_search_results.search_results:
            questions_map[data.question_id] = data.retrieved_sources

        for question in questions_map:
            if question not in original_questions:
                raise EvaluationError(
                    f"question with id: {question}"
                    " not found in the dataset"
                )

        recall_k: dict[int, float] = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
        number_of_questions = 0
        for qustion in dataset.rag_questions:
            if qustion.question_id not in questions_map:
                continue
            number_of_questions += 1
            for k in recall_k:
                result = 0
                sources = cast(AnsweredQuestion, qustion).sources
                for source in sources:
                    for user_source in questions_map[qustion.question_id][:k]:
                        if source.file_path == user_source.file_path:
                            first = max(
                                source.first_character_index,
                                user_source.first_character_index,
                            )
                            last = min(
                                source.last_character_index,
                                user_source.last_character_index,
                            )
                            intersection = max(0, last - first)
                            union = (
                                len(user_source) + len(source) - intersection
                            )

                            IoO = intersection / union
                            if IoO >= 0.05:
                                result += 1
                                break
                if len(sources) > 0:
                    recall_k[k] += result / len(sources)
        if number_of_questions:
            for k in recall_k:
                recall_k[k] /= number_of_questions

        print("Evaluation Results")
        print(f"Questions evaluated: {len(questions_map)}")
        print("=" * 35, "\n")
        for k in recall_k:
            print(
                f" Recall@{k}: {recall_k[k]:.3f} ({recall_k[k]*100:.1f})%"
                )
        print({f"recall@{k}": recall_k[k] for k in recall_k})
