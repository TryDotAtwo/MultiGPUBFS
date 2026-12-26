# Постоянное правило для действующей цели и всех продолжений

При каждом продолжении выбирай крупное улучшение по измеренному узкому месту. Всю разработку, включая байесовский селектор, автоспециализацию и оптимизации, веди в общем виде. Строго запрещена прямая и косвенная подгонка под модели оборудования, количество GPU, семейства графов, имена, n, k и отдельные замеры, в том числе через эквивалентные признаки, таблицы скоростей, пороги или веса. Принимай решения по общим свойствам задачи, доказанным условиям применимости, фактическим возможностям, топологии, живой памяти и наблюдениям текущего исполнения. Примеры служат для проверки и не определяют политику. Не переноси измеренную скорость между несопоставимыми конфигурациями.

Действующая цель с обязательным правилом в начале записана в [docs/active-goal.md](docs/active-goal.md). При продолжении применяй это правило ко всем её пунктам.

# Remote execution and artifact storage

- Work through the public [GitHub repository](https://github.com/TryDotAtwo/MultiGPUBFS) and [Hugging Face results dataset](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results). Use connected services or remote workers for source changes, builds, tests, rental control and transfers. Keep the user's computer out of the execution and data paths, including SSH control, caches, downloads and temporary files.
- Use a GitHub revision for the code. Write public results directly from a remote worker to Hugging Face. Record the revision and relevant paths with the comparison. Keep credentials, private inputs and any restricted artifacts separate with their existing access controls.
- Before removing unique evidence, preserve it on HF with its existing privacy, pin the revision, and verify remote size, SHA-256 and authorized access. Reproducible synthetic payloads may be removed after preserving reports and reproduction source.
- Delete owned temporary payloads on the worker promptly after verification. Coordinate ownership with other active project chats. Preserve active launch files and never clean another chat's worktree or live files.
