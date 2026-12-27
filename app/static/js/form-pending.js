"use strict";

document.querySelectorAll("[data-dismissible-tip]").forEach((tip) => {
  const closeButton = tip.querySelector("[data-dismiss-tip]");
  closeButton?.addEventListener("click", () => tip.remove());
});

const chatScrollStorageKey = "chat-scroll-after-send";
const submittedChatPath = sessionStorage.getItem(chatScrollStorageKey);
const chatComposer = document.querySelector("form.chat-composer");
// A failed request renders the chat at the form's URL, so use the chat's own URL.
const currentChatPath = chatComposer?.dataset.chatUrl
  ? new URL(chatComposer.dataset.chatUrl, window.location.href).pathname
  : window.location.pathname;
const slowAnswerSeconds = 30;
const serviceRecheckMilliseconds = 30000;
let scrollToLatestMessage = null;

if (submittedChatPath) {
  sessionStorage.removeItem(chatScrollStorageKey);
  if (submittedChatPath === currentChatPath) {
    scrollToLatestMessage = () => {
      const target =
        document.querySelector(".chat-main .alert") ||
        document.querySelector(".message-list")?.lastElementChild;
      target?.scrollIntoView({ block: "end" });
    };
    requestAnimationFrame(scrollToLatestMessage);
  }
}

// The back button can restore a page frozen in its pending state.
window.addEventListener("pageshow", (event) => {
  if (event.persisted && chatComposer?.getAttribute("aria-busy") === "true") {
    window.location.replace(chatComposer.dataset.chatUrl);
  }
});

const serviceStateLabels = {
  available: "доступно",
  degraded: "возможны сбои",
  unavailable: "недоступно",
};

document.querySelectorAll("[data-service-status]").forEach((panel) => {
  const details = panel.querySelector("[data-status-details]");
  const summary = panel.querySelector("[data-status-summary]");
  const list = panel.querySelector("[data-status-list]");
  const refreshButton = panel.querySelector("[data-status-refresh]");
  const dock = panel.closest(".chat-dock");
  let recheckTimer = null;

  const showStatus = (state, message, services = []) => {
    // Open the explanation once per outage; an error alert already contains it.
    if (state !== panel.dataset.state) {
      details.open =
        state === "unavailable" && !document.querySelector(".chat-main .alert");
    }
    panel.dataset.state = state;
    if (summary.textContent !== message) {
      summary.textContent = message;
    }
    list.replaceChildren(
      ...services.map((service) => {
        const item = document.createElement("li");
        const label = document.createElement("strong");
        label.textContent = `${service.label} — ${
          serviceStateLabels[service.state] || service.state
        }. `;
        item.append(label, service.message);
        return item;
      }),
    );
    dock?.parentElement.style.setProperty(
      "--chat-dock-height",
      `${dock.offsetHeight}px`,
    );
    scrollToLatestMessage?.();
    scrollToLatestMessage = null;
  };

  const checkServices = async (refresh) => {
    window.clearTimeout(recheckTimer);
    refreshButton.disabled = true;
    try {
      const response = await fetch(
        `${panel.dataset.statusUrl}${refresh ? "?refresh=true" : ""}`,
      );
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const status = await response.json();
      if (!status.can_answer) {
        showStatus(
          "unavailable",
          "Сейчас ответ получить нельзя",
          status.services,
        );
      } else if (status.services.some(({ state }) => state === "degraded")) {
        showStatus("degraded", "Ответ может не прийти", status.services);
      } else {
        showStatus("available", "Нейросеть готова отвечать", status.services);
      }
    } catch {
      showStatus(
        "unavailable",
        "Приложение не отвечает. Проверьте, что веб-сервер запущен.",
      );
    } finally {
      refreshButton.disabled = false;
    }
    if (panel.dataset.state !== "available") {
      recheckTimer = window.setTimeout(recheckWhenVisible, serviceRecheckMilliseconds);
    }
  };

  const recheckWhenVisible = () => {
    // Do not repeat checks in a hidden tab or while an answer is being prepared.
    if (document.hidden || chatComposer?.getAttribute("aria-busy") === "true") {
      recheckTimer = window.setTimeout(recheckWhenVisible, serviceRecheckMilliseconds);
      return;
    }
    checkServices(true);
  };

  refreshButton.addEventListener("click", () => checkServices(true));
  panel.hidden = false;
  checkServices(false);
});

const createPendingAnswer = (message) => {
  const card = document.createElement("li");
  card.className = "message-card message-assistant message-pending";
  // The form's live region already announces the pending state.
  card.setAttribute("aria-hidden", "true");

  const dots = document.createElement("span");
  dots.className = "typing-dots";
  for (let index = 0; index < 3; index += 1) {
    dots.append(document.createElement("span"));
  }

  const label = document.createElement("span");
  label.textContent = message;

  const elapsed = document.createElement("span");
  elapsed.className = "message-time";

  const startedAt = Date.now();
  const updateElapsed = () => {
    const seconds = Math.floor((Date.now() - startedAt) / 1000);
    elapsed.textContent =
      seconds < 60
        ? `${seconds} с`
        : `${Math.floor(seconds / 60)} мин ${seconds % 60} с`;
    if (seconds >= slowAnswerSeconds) {
      label.textContent =
        "Ответ ещё готовится. Это может занять несколько минут, не закрывайте страницу.";
    }
  };
  updateElapsed();
  window.setInterval(updateElapsed, 1000);

  card.append(dots, label, elapsed);
  return card;
};

document.querySelectorAll(".chat-sidebar-delete-form").forEach((form) => {
  form.addEventListener("submit", (event) => {
    if (!form.querySelector('input[name="chat_ids"]:checked')) {
      event.preventDefault();
      const pendingStatus = form.querySelector("[data-pending-status]");
      if (pendingStatus) {
        pendingStatus.textContent = "Выберите чаты для удаления.";
        pendingStatus.hidden = false;
      }
    }
  });
});

document.querySelectorAll(".chat-main").forEach((chatMain) => {
  const messageList = chatMain.querySelector(".message-list");
  const messageInput = chatMain.querySelector('.chat-composer [name="content"]');
  const editStatus = chatMain.querySelector("[data-question-edit-status]");

  if (!messageList || !messageInput || !editStatus) {
    return;
  }

  const resizeMessageInput = () => {
    if (messageInput instanceof HTMLTextAreaElement) {
      messageInput.style.removeProperty("width");
      messageInput.style.height = "auto";
      messageInput.style.height = `${messageInput.scrollHeight}px`;
    }
  };

  messageInput.addEventListener("input", resizeMessageInput);
  window.addEventListener("resize", resizeMessageInput);
  resizeMessageInput();

  messageList.addEventListener("click", (event) => {
    if (!(event.target instanceof Element)) {
      return;
    }

    const editButton = event.target.closest("[data-edit-question]");
    if (!editButton) {
      return;
    }

    const question = editButton
      .closest(".message-card")
      ?.querySelector(".message-text")?.textContent;
    if (!question) {
      return;
    }

    messageInput.value = question;
    resizeMessageInput();
    messageInput.focus();
    editStatus.textContent =
      "Вопрос загружен. Отредактируйте его и отправьте повторно.";
  });
});

document.querySelectorAll("[data-document-chat-form]").forEach((form) => {
  const documentCheckboxes = Array.from(form.elements).filter(
    (element) => element.name === "document_ids" && element.type === "checkbox",
  );
  const submitButton = form.querySelector('button[type="submit"]');
  const pendingStatus = form.querySelector("[data-pending-status]");
  const hasSelectedDocument = () =>
    documentCheckboxes.some((checkbox) => checkbox.checked);

  const updateSubmitButton = () => {
    if (submitButton) {
      submitButton.disabled = !hasSelectedDocument();
    }
    if (hasSelectedDocument() && pendingStatus) {
      pendingStatus.textContent = "";
      pendingStatus.hidden = true;
    }
  };

  documentCheckboxes.forEach((checkbox) => {
    checkbox.addEventListener("change", updateSubmitButton);
  });
  updateSubmitButton();

  form.addEventListener("submit", (event) => {
    if (!hasSelectedDocument()) {
      event.preventDefault();
      if (pendingStatus) {
        pendingStatus.textContent = "Выберите документы для чата.";
        pendingStatus.hidden = false;
      }
    }
  });
});

const uploadStepLabels = {
  upload: "Загрузка файла",
  extraction: "Извлечение текста",
  ocr: "Распознавание OCR",
  storage: "Сохранение данных",
  embeddings: "Создание embeddings",
  indexing: "Индексация в Qdrant",
};
const uploadStepStatusLabels = {
  pending: "Ожидает",
  processing: "Выполняется",
  completed: "Готово",
  failed: "Ошибка",
};

document.querySelectorAll("form[data-vector-upload-form]").forEach((form) => {
  const progress = document.querySelector("[data-upload-progress]");
  const badge = progress?.querySelector("[data-upload-badge]");
  const statusMessage = progress?.querySelector("[data-upload-message]");
  const pagesRemaining = progress?.querySelector("[data-pages-remaining]");
  const fileInput = form.querySelector('input[type="file"]');
  const uploadStatus = document.querySelector("[data-vector-upload-status]");

  if (!progress || !badge || !statusMessage || !fileInput) {
    return;
  }

  const setStepStatus = (step, status) => {
    const row = progress.querySelector(`[data-upload-step="${step}"]`);
    if (!row) {
      return;
    }

    row.hidden = false;
    row.dataset.status = status;
    const indicator = row.querySelector(".upload-step-indicator");
    const statusLabel = row.querySelector("[data-step-status]");
    if (indicator) {
      indicator.textContent =
        status === "completed" ? "✓" : status === "failed" ? "!" : "○";
    }
    if (statusLabel) {
      statusLabel.textContent = uploadStepStatusLabels[status] || status;
    }
  };

  const setOverallStatus = (status, message) => {
    badge.dataset.status = status;
    badge.textContent =
      status === "completed"
        ? "Готово"
        : status === "failed"
          ? "Ошибка"
          : status === "processing"
            ? "Обработка"
            : "Ожидает";
    statusMessage.textContent = message;
  };

  const resetProgress = () => {
    if (pagesRemaining) {
      pagesRemaining.textContent = "";
      pagesRemaining.hidden = true;
    }
    progress.querySelectorAll("[data-upload-step]").forEach((row) => {
      row.dataset.status = "pending";
      row.hidden = row.dataset.uploadStep === "ocr";
      row.querySelector(".upload-step-indicator").textContent = "○";
      row.querySelector("[data-step-status]").textContent =
        uploadStepStatusLabels.pending;
    });
  };

  const finishProgress = () => {
    progress.querySelectorAll('[data-upload-step][data-status="pending"]').forEach(
      (row) => {
        row.hidden = true;
      },
    );
    if (uploadStatus) {
      uploadStatus.hidden = true;
    }
  };

  const handleUploadEvent = (uploadEvent) => {
    if (uploadEvent.event === "page_progress") {
      if (pagesRemaining) {
        pagesRemaining.textContent =
          `Осталось обработать страниц: ${uploadEvent.remaining_pages} ` +
          `из ${uploadEvent.total_pages}.`;
        pagesRemaining.hidden = false;
      }
      return false;
    }

    if (uploadEvent.event === "progress") {
      setStepStatus(uploadEvent.step, uploadEvent.status);
      if (uploadEvent.status === "processing") {
        setOverallStatus(
          "processing",
          `${uploadStepLabels[uploadEvent.step] || "Обработка"}...`,
        );
      } else if (uploadEvent.status === "failed" && uploadEvent.message) {
        setOverallStatus("processing", uploadEvent.message);
      }
      return false;
    }

    if (uploadEvent.event === "completed") {
      progress.querySelectorAll('[data-upload-step][data-status="processing"]')
        .forEach((row) => setStepStatus(row.dataset.uploadStep, "completed"));
      finishProgress();
      setOverallStatus("completed", uploadEvent.message);
      return true;
    }

    if (uploadEvent.event === "failed") {
      setStepStatus(uploadEvent.step, "failed");
      setOverallStatus(
        "failed",
        `${uploadStepLabels[uploadEvent.step] || "Обработка"}: ${uploadEvent.message}`,
      );
      finishProgress();
      return true;
    }

    return false;
  };

  const readProgressStream = async (response) => {
    const reader = response.body?.getReader();
    if (!reader) {
      throw new Error("Прогресс обработки недоступен.");
    }

    const decoder = new TextDecoder();
    let buffer = "";
    let terminalEventReceived = false;

    while (!terminalEventReceived) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });

      let frameEnd = buffer.indexOf("\n\n");
      while (frameEnd !== -1) {
        const frame = buffer.slice(0, frameEnd);
        buffer = buffer.slice(frameEnd + 2);
        const dataLine = frame.split("\n").find((line) => line.startsWith("data: "));
        if (dataLine) {
          terminalEventReceived = handleUploadEvent(
            JSON.parse(dataLine.slice(6)),
          );
        }
        frameEnd = buffer.indexOf("\n\n");
      }

      if (done) {
        break;
      }
    }

    await reader.cancel();
    if (!terminalEventReceived) {
      throw new Error("Поток обновлений завершился до окончания обработки.");
    }
  };

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length && form.getAttribute("aria-busy") !== "true") {
      form.requestSubmit();
    }
  });

  form.addEventListener("submit", async (event) => {
    if (event.defaultPrevented || form.getAttribute("aria-busy") === "true") {
      event.preventDefault();
      return;
    }

    event.preventDefault();
    const formData = new FormData(form);
    resetProgress();
    setStepStatus("upload", "processing");
    setOverallStatus("processing", "Файл передаётся на сервер.");
    form.setAttribute("aria-busy", "true");
    fileInput.disabled = true;

    if (form.matches("[data-vector-upload-form]")) {
      if (uploadStatus) {
        uploadStatus.hidden = false;
      }
    }

    try {
      const response = await fetch(form.action, {
        method: "POST",
        body: formData,
        headers: { Accept: "text/event-stream" },
      });

      if (response.headers.get("content-type")?.includes("text/event-stream")) {
        await readProgressStream(response);
      } else {
        const html = await response.text();
        const parsed = new DOMParser().parseFromString(html, "text/html");
        const message =
          parsed.querySelector(".alert-error")?.textContent.trim() ||
          "Не удалось принять файл. Проверьте PDF и повторите попытку.";
        setStepStatus("upload", "failed");
        setOverallStatus("failed", message);
        finishProgress();
      }
    } catch {
      setOverallStatus(
        "processing",
        "Соединение прервано. Обработка может продолжаться на сервере; проверьте список документов.",
      );
    } finally {
      form.removeAttribute("aria-busy");
      fileInput.disabled = false;
      fileInput.value = "";
    }
  });
});

document
  .querySelectorAll(
    "form[data-pending-message]:not([data-vector-upload-form]), form.chat-composer",
  )
  .forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (event.defaultPrevented || form.getAttribute("aria-busy") === "true") {
        event.preventDefault();
        return;
      }

      if (
        form.dataset.confirmMessage &&
        !window.confirm(form.dataset.confirmMessage)
      ) {
        event.preventDefault();
        return;
      }

      const messageInput = form.querySelector('[name="content"]');
      const pendingMessage =
        form.dataset.pendingMessage || messageInput?.dataset.pendingMessage;
      const pendingStatus = form.querySelector("[data-pending-status]");
      const submitButton = form.querySelector('button[type="submit"]');

      if (!pendingMessage || !pendingStatus || !submitButton) {
        return;
      }

      pendingStatus.textContent = pendingMessage;
      pendingStatus.hidden = false;
      submitButton.textContent =
        form.dataset.pendingLabel || submitButton.textContent;
      submitButton.disabled = true;
      form.setAttribute("aria-busy", "true");

      const messageList = document.querySelector(".message-list");

      if (
        form.classList.contains("chat-composer") &&
        messageInput &&
        messageList
      ) {
        const content = messageInput.value.trim();
        if (!content) {
          return;
        }

        sessionStorage.setItem(chatScrollStorageKey, currentChatPath);

        const submittedContent = document.createElement("input");
        submittedContent.type = "hidden";
        submittedContent.name = messageInput.name;
        submittedContent.value = content;
        form.append(submittedContent);
        messageInput.removeAttribute("name");

        messageList.querySelector(".empty-chat")?.remove();

        const messageCard = document.createElement("li");
        messageCard.className = "message-card message-user";

        const messageHeader = document.createElement("div");
        messageHeader.className = "message-header";

        const messageRole = document.createElement("span");
        messageRole.className = "message-role";
        messageRole.textContent = "Вы";

        const messageTime = document.createElement("span");
        messageTime.className = "message-time";
        messageTime.textContent = new Date()
          .toLocaleString("sv-SE", { hour12: false })
          .slice(0, 16);

        const messageText = document.createElement("div");
        messageText.className = "message-text";
        messageText.textContent = content;

        const editButton = document.createElement("button");
        editButton.className = "message-edit-question";
        editButton.type = "button";
        editButton.dataset.editQuestion = "";
        editButton.textContent = "Редактировать вопрос";

        messageHeader.append(messageRole, messageTime);
        messageCard.append(messageHeader, messageText, editButton);
        const pendingAnswer = createPendingAnswer(pendingMessage);
        messageList.append(messageCard, pendingAnswer);
        messageInput.value = "";
        messageInput.dispatchEvent(new Event("input", { bubbles: true }));
        pendingAnswer.scrollIntoView({ block: "end" });
      }
    });
  });
