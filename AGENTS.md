# Постоянное правило для действующей цели и всех продолжений

При каждом продолжении выбирай крупное улучшение по измеренному узкому месту. Всю разработку, включая байесовский селектор, автоспециализацию и оптимизации, веди в общем виде. Строго запрещена прямая и косвенная подгонка под модели оборудования, количество GPU, семейства графов, имена, n, k и отдельные замеры, в том числе через эквивалентные признаки, таблицы скоростей, пороги или веса. Принимай решения по общим свойствам задачи, доказанным условиям применимости, фактическим возможностям, топологии, живой памяти и наблюдениям текущего исполнения. Примеры служат для проверки и не определяют политику. Не переноси измеренную скорость между несопоставимыми конфигурациями.

Действующая цель с обязательным правилом в начале записана в [docs/active-goal.md](docs/active-goal.md). При продолжении применяй это правило ко всем её пунктам.

# Artifact storage

- Do not store large BFS states, downloaded GPU evidence, or synthetic SSD stress payloads on the user's C: drive. Keep them on the GPU host and Hugging Face.
- Keep only source, small logs, manifests, configuration, checksum receipts, and concise validation reports locally. Upload existing large files directly without making another archive or cache copy on C:.
- Before removing unique local evidence, preserve it on HF with its existing privacy, pin the revision, and verify remote size, SHA-256, and authenticated access. Reproducible synthetic payloads may be removed after preserving reports and reproduction source.
- Delete owned temporary payloads promptly after verification. Coordinate ownership with other active project chats; preserve active launch files and never clean another chat's worktree or live files.
- Avoid large local HF downloads and caches. Read state payloads and perform SSD stress on the GPU host; local tests must use small fixtures.
