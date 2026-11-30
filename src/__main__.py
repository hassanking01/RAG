from typing import Any


if "__main__" == __name__:

    try:
        import fire
        from src.rag import RAG
        from rich import print
        from sys import argv
        from .errors import (
            MaxChunkSizeError,
            Patherror,
            EmptyData,
            EvaluationError,
            ModelError,
        )

        rag = RAG()

        commands = {
            "index": rag.index,
            "search": rag.search,
            "search_dataset": rag.search_dataset,
            "answer": rag.answer,
            "answer_dataset": rag.answer_dataset,
            "evaluate": rag.evaluate,
        }

        dict_funcs = dir(commands)
        not_allowed = list(arg for arg in argv[1:] if arg in dict_funcs)
        if not_allowed:
            print(
                "the following arguments are not part of this cli: "
                f"{not_allowed}"
            )
            print(f"this is the only funtions allowd {list(commands.keys())}")
            exit()

        def serialize(
                result: dict[str, Any] | Any
        ) -> None | Any:
            if result is commands:
                return result
            if result:
                print(result)
            return None
        fire.Fire(commands, serialize=serialize)

    except KeyboardInterrupt:
        print("good bye")
    except (
        MaxChunkSizeError,
        Patherror,
        EmptyData,
        EvaluationError,
        ModelError,
        ValueError,
        IndexError,
    ) as e:
        print(f"[red]{e.__class__.__name__}[/red]:", e)
    except BaseException as e:
        print("BaseException", e)
