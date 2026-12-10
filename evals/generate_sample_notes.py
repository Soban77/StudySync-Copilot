from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas


PAGES = [
    (
        "1. Operating System Foundations",
        [
            "An operating system (OS) is the software layer that manages computer hardware and provides "
            "services to application programs. Its goals include sharing processor and memory resources, "
            "offering convenient abstractions, and protecting programs from one another. The kernel is "
            "the privileged core of the OS; system utilities and applications run outside the kernel.",
            "Modern processors provide at least two execution modes. User mode restricts instructions "
            "that could directly control devices or alter protection settings. Kernel mode permits the "
            "OS to perform those operations. A program requests a protected service through a system "
            "call, which causes a controlled trap into the kernel. The kernel checks the request, "
            "performs or schedules the operation, and returns a result to user mode.",
            "An interrupt is a signal that makes the processor pause its current instruction stream and "
            "transfer control to a handler. Hardware devices use interrupts to report events such as "
            "completed input or output. A system call is initiated by a running program; a hardware "
            "interrupt is asynchronous to that program. Both transfer execution to privileged OS code, "
            "but their causes differ.",
            "The OS exposes abstractions such as processes, files, and virtual memory so applications "
            "need not manage device registers directly. Resource management must also balance efficiency "
            "with isolation: one process should not read another process's protected memory or issue "
            "arbitrary device commands. The kernel is the trusted component that enforces these rules.",
        ],
    ),
    (
        "2. Processes and Context Switching",
        [
            "A process is a program in execution together with its current state and allocated resources. "
            "The OS represents each process with a process control block (PCB). A PCB commonly records "
            "the process identifier, current state, program counter, CPU registers, scheduling "
            "information, memory-management data, and open-file information.",
            "A process moves through states during its lifetime. A new process is being created. A ready "
            "process can run but is waiting for a CPU. A running process currently owns a processor. A "
            "blocked process is waiting for an event, often completion of input or output, and cannot "
            "make progress on the CPU. A terminated process has finished or has been stopped.",
            "A context switch occurs when the OS stops one process and arranges for another to run. The "
            "kernel saves the outgoing process's program counter and registers in its PCB, selects a "
            "ready process, restores that process's saved state, and returns to it. Switching has a "
            "cost: time spent saving and restoring state is overhead rather than application work.",
            "If a running process requests input and must wait, the OS can mark it blocked and select a "
            "different ready process. When the device signals completion, the OS can move the waiting "
            "process back to the ready state. A blocked process is not the same as a ready process: the "
            "former awaits an event, while the latter is eligible to be scheduled immediately.",
        ],
    ),
    (
        "3. Threads and Concurrency",
        [
            "A thread is an execution path within a process. Threads in the same process share its "
            "address space and resources, including code, global data, and open files. Each thread has "
            "its own program counter, register set, and stack. Creating or switching between threads "
            "within one process can be less expensive than switching between processes.",
            "Concurrency means that multiple activities make progress during overlapping periods; on a "
            "single processor they may take turns, while multiple processors can execute them at the "
            "same time. A race condition occurs when a result depends on the timing or interleaving of "
            "operations that access shared data.",
            "A critical section is code that accesses shared state and therefore must not be executed "
            "concurrently by conflicting threads. A correct critical-section solution aims for mutual "
            "exclusion, progress when the section is free, and bounded waiting so a thread is not "
            "postponed forever. A mutex is a lock that a thread acquires before entering and releases "
            "after leaving the protected section.",
            "For example, two threads that both read a shared counter, add one, and write it back can "
            "lose an update if their steps interleave. Protecting the read-modify-write sequence with "
            "the same mutex makes it appear indivisible to the competing threads. Locking unrelated "
            "operations unnecessarily can reduce concurrency.",
        ],
    ),
    (
        "4. CPU Scheduling",
        [
            "The CPU scheduler chooses a process from the ready queue. Scheduling policies trade off "
            "throughput, fairness, waiting time, and responsiveness. In first-come, first-served (FCFS), "
            "the process that arrived earliest runs first; a long job can make short jobs wait behind it.",
            "Shortest-job-first (SJF) selects the ready job with the smallest expected CPU burst. When "
            "burst lengths are known, SJF minimizes average waiting time for a batch of jobs, but long "
            "jobs may starve if short jobs keep arriving. Real systems often estimate future bursts "
            "rather than knowing them exactly.",
            "Round robin (RR) assigns each ready process a time quantum. If a process does not finish "
            "before its quantum expires, a timer interrupt returns control to the OS and the process is "
            "placed at the end of the ready queue. A very large quantum approaches FCFS behavior; a "
            "very small quantum improves response but increases context-switch overhead.",
            "Turnaround time is the elapsed time from submission to completion. Waiting time is the "
            "total time spent in the ready queue. Response time is the time from submission until the "
            "process first receives the CPU. These measures are different: a process can respond "
            "quickly but still have a long turnaround time if it later waits or performs lengthy work.",
        ],
    ),
    (
        "5. Synchronization with Semaphores",
        [
            "A semaphore is a synchronization object with an integer value and atomic operations "
            "commonly named wait and signal. A wait operation decrements the value when a resource is "
            "available; otherwise the calling thread waits. A signal operation increments the value "
            "and may wake a waiting thread. Atomicity prevents two threads from observing an "
            "inconsistent update to the semaphore itself.",
            "A counting semaphore can represent several identical available resources. A binary "
            "semaphore has values used to represent availability or unavailability and can be used to "
            "guard a critical section. A mutex is usually preferable for ordinary mutual exclusion "
            "because it records ownership and has clearer lock-and-unlock semantics.",
            "In the bounded-buffer producer-consumer problem, producers add items to a finite buffer "
            "and consumers remove them. A semaphore named empty counts free slots; a semaphore named "
            "full counts occupied slots; a mutex protects modifications to the buffer. A producer "
            "waits for an empty slot, locks the buffer, inserts an item, unlocks it, and signals full. "
            "A consumer performs the complementary sequence.",
            "Synchronization must protect the shared data as well as coordinate when work is allowed. "
            "Incorrect ordering can leave threads waiting indefinitely or permit buffer underflow and "
            "overflow. Tests should include concurrent producers and consumers rather than only "
            "single-threaded execution.",
        ],
    ),
    (
        "6. Deadlocks",
        [
            "A deadlock is a situation in which a set of processes or threads are permanently blocked, "
            "each waiting for a resource or event that another member of the set must provide. A "
            "resource-allocation graph can help show which processes hold resources and which are "
            "waiting for them.",
            "Four conditions must hold simultaneously for a resource deadlock: mutual exclusion, where "
            "a resource is usable by only one process at a time; hold and wait, where a process holds "
            "resources while requesting more; no preemption, where resources cannot be forcibly taken "
            "away; and circular wait, where a cycle of processes each waits for a resource held by the "
            "next process in the cycle.",
            "Deadlock prevention designs the system so at least one of the four conditions cannot hold. "
            "For example, a global ordering for acquiring locks can prevent circular wait. Prevention "
            "may limit resource use or reduce concurrency. Deadlock avoidance instead examines a "
            "proposed allocation and grants it only if the resulting state remains safe.",
            "A safe state is one in which there is some order for all processes to finish, given the "
            "resources currently available and the maximum remaining demands they may declare. The "
            "Banker's algorithm tests for such an order before approving a request. Avoidance needs "
            "information about maximum demands and is distinct from prevention, which removes a "
            "necessary deadlock condition in advance.",
        ],
    ),
    (
        "7. Address Translation and Paging",
        [
            "Virtual memory gives each process an address space that is translated to physical memory. "
            "With paging, virtual memory is divided into fixed-size pages and physical memory into "
            "same-size frames. A virtual address contains a page number and an offset within that page. "
            "The offset is preserved during translation.",
            "A page table maps virtual page numbers to physical frame numbers and records status and "
            "protection information. The memory-management unit uses this mapping to form a physical "
            "address. Page tables allow a process's pages to occupy noncontiguous physical frames.",
            "A translation lookaside buffer (TLB) is a small, fast cache of recent page-table "
            "translations. On a TLB hit, the frame mapping is available without another page-table "
            "memory access. On a TLB miss, the processor or OS obtains the mapping from the page table "
            "and may cache it in the TLB. A TLB miss is not automatically a page fault.",
            "Address translation also checks access permissions. A write to a read-only page or an "
            "access to an unmapped address can raise a protection exception. Separate address spaces "
            "and page permissions help isolate processes while allowing the OS to share selected "
            "read-only pages.",
        ],
    ),
    (
        "8. Virtual Memory and Page Replacement",
        [
            "Demand paging loads a page into physical memory only when a process first tries to use it. "
            "If the referenced page is not resident, the processor raises a page fault. The OS checks "
            "whether the reference is valid, locates the page on storage, obtains a free frame or "
            "chooses a victim page, loads the requested page, updates the mapping, and restarts the "
            "instruction.",
            "A page fault is a control event that requires OS work and storage access; it is more "
            "expensive than a TLB miss. If a dirty victim page has been modified, it must be written "
            "back before its frame can be reused. If no free frame exists, the page-replacement policy "
            "selects which resident page to evict.",
            "FIFO replacement evicts the page that has been resident longest. Least recently used "
            "(LRU) replacement evicts the page whose most recent reference is farthest in the past, "
            "using recent history as a predictor of future use. FIFO can exhibit Belady's anomaly, in "
            "which adding frames increases the number of page faults for some reference strings.",
            "Thrashing occurs when a process or system spends most of its time servicing page faults "
            "instead of executing useful work. It often indicates that the active working sets do not "
            "fit in available frames. Reducing the degree of multiprogramming or allocating more "
            "frames to the affected working sets can reduce the pressure.",
        ],
    ),
    (
        "9. Files and File-System Organization",
        [
            "A file system provides persistent named objects and operations such as create, read, "
            "write, and delete. Directories map human-readable names to file-system records. An inode "
            "stores metadata such as file type, owner, permissions, size, timestamps, and references "
            "to the file's data blocks; in a Unix-style design, the filename is stored in a directory "
            "entry rather than in the inode.",
            "Contiguous allocation stores a file in adjacent blocks and supports efficient sequential "
            "access, but growing a file can be difficult. Linked allocation connects blocks with "
            "pointers and permits growth, but random access is slow. Indexed allocation uses an index "
            "of block addresses so a file's blocks need not be adjacent.",
            "Many file systems group blocks into extents, which describe runs of adjacent blocks and "
            "combine compact metadata with efficient sequential access. Caches keep recently used "
            "file-system data in memory to avoid repeated storage operations. Buffering and caching "
            "serve different purposes: buffering accommodates data transfer, while caching retains "
            "copies for likely reuse.",
            "A journaling file system records intended metadata updates in a journal before applying "
            "them to the main structures. After a crash, the system can replay or discard incomplete "
            "transactions to restore a consistent metadata state. Journaling improves recovery from "
            "interruption but does not replace backups or guarantee that every recent user-data write "
            "has reached durable storage.",
        ],
    ),
    (
        "10. Storage and Input/Output",
        [
            "Hard disk drives (HDDs) use rotating magnetic media and mechanical heads. Solid-state "
            "drives (SSDs) use flash memory and have no moving parts. Their performance characteristics "
            "differ: HDD access includes seek and rotational delay, while SSD access avoids those "
            "mechanical delays but still has controller and flash-management costs.",
            "For a disk with moving heads, FCFS services requests in arrival order. Shortest-seek-time "
            "first (SSTF) chooses the request nearest the current head position and can delay distant "
            "requests. SCAN moves the head in one direction servicing requests, then reverses direction, "
            "like an elevator. These policies trade average movement against fairness.",
            "The OS can handle device input and output with programmed I/O, interrupts, or direct memory "
            "access (DMA). With DMA, a device controller transfers a block between the device and "
            "memory with limited CPU involvement. The controller typically raises an interrupt when "
            "the transfer completes, allowing the OS to process completion and wake a waiting process.",
            "Buffering temporarily holds data while it moves between components with different speeds "
            "or transfer sizes. Caching retains a copy because it may be requested again. Journaling "
            "uses an ordered log of file-system updates to recover metadata consistency after a crash. "
            "These techniques solve related but distinct I/O and reliability problems.",
        ],
    ),
]


def main() -> None:
    output = Path(__file__).resolve().parent / "sample_notes.pdf"
    pdf = canvas.Canvas(str(output), pagesize=letter, pageCompression=1)
    page_width, page_height = letter
    for page_number, (title, paragraphs) in enumerate(PAGES, start=1):
        pdf.setTitle("Operating Systems: University Lecture Handout")
        pdf.setAuthor("StudySpace Baseline Evaluation")
        pdf.setFont("Times-Bold", 17)
        pdf.drawString(54, page_height - 54, title)
        pdf.setFont("Times-Roman", 9.5)
        y = page_height - 82
        for paragraph in paragraphs:
            for line in simpleSplit(paragraph, "Times-Roman", 9.5, page_width - 108):
                if y < 62:
                    raise ValueError(f"Content overflows page {page_number}")
                pdf.drawString(54, y, line)
                y -= 13
            y -= 10
        pdf.setFont("Times-Italic", 8)
        pdf.drawString(54, 35, "Operating Systems - StudySpace Baseline Handout")
        pdf.drawRightString(page_width - 54, 35, f"Page {page_number} of {len(PAGES)}")
        pdf.showPage()
    pdf.save()
    print(f"Created {output} ({output.stat().st_size} bytes, {len(PAGES)} pages)")


if __name__ == "__main__":
    main()
