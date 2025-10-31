from hatchet_client import hatchet
from workflows.first_workflow import compose_tweet


def main() -> None:
    worker = hatchet.worker("test-worker", workflows=[compose_tweet])
    worker.start()


if __name__ == "__main__":
    main()
