#include "LNSW.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <queue>
#include <limits>
#include "LNS.h"

LNSW::LNSW(const Instance& instance, double time_limit, int neighbor_size, int screen,
           double base_penalty, double penalty_delta, int max_iterations,
           double goal_penalty_threshold, int beam_width, int penalty_perturbation,
           bool enable_post_lns, bool enable_fallback, double fallback_time_ratio) :
        BasicLNS(instance, time_limit, neighbor_size, screen),
        table(base_penalty), base_penalty(base_penalty), penalty_delta(penalty_delta),
        max_iterations(max_iterations), goal_penalty_threshold(goal_penalty_threshold),
        beam_width(beam_width), penalty_perturbation_interval(penalty_perturbation),
        post_lns_enabled(enable_post_lns),
        fallback_enabled(enable_fallback),
        fallback_ratio(fallback_time_ratio)
{
    int N = instance.getDefaultNumberOfAgents();
    agents.resize(N);
    for (int i = 0; i < N; ++i)
    {
        agents[i].id = i;
        agents[i].solver = new WeightAStar(instance, i, table, instance.map_size, screen);
    }
}

LNSW::~LNSW() = default;

bool LNSW::initializeSolutions()
{
    sum_of_distances = 0;
    path_cost_sum = 0;
    total_weighted_cost = 0;
    sum_of_costs = 0;
    int num_agents = instance.getDefaultNumberOfAgents();
    dynamic_heuristic_cache.assign(num_agents, {});
    cached_shortest_distances.assign(num_agents, {});
    goal_owner_map.assign(instance.map_size, -1);
    last_arrival_time.assign(num_agents, -1);
    for (auto& agent : agents)
    {
        goal_owner_map[agent.solver->goal_location] = agent.id;
        if (screen >= 4)
        {
            cout << "[LNSW][Debug] Computing heuristic for agent " << agent.id
                 << " start = " << agent.solver->start_location << endl;
        }
        sum_of_distances += agent.solver->my_heuristic[agent.solver->start_location];
        if (screen >= 4)
        {
            cout << "[LNSW][Debug] Heuristic value = "
                 << agent.solver->my_heuristic[agent.solver->start_location] << endl;
        }
        
        auto path = agent.solver->findWeightedPath();
        if (screen >= 4)
        {
            cout << "[LNSW][Debug] Planned path length = " << path.size() << endl;
        }
        if (path.empty())
            return false;
        if (!insertAgentPath(agent.id, path))
            return false;
        // Precompute BFS distances from this agent's start location
        vector<int> dist(instance.map_size, std::numeric_limits<int>::max());
        std::queue<int> bfs;
        dist[agent.solver->start_location] = 0;
        bfs.push(agent.solver->start_location);
        while (!bfs.empty())
        {
            int loc = bfs.front();
            bfs.pop();
            for (int next : instance.getNeighbors(loc))
            {
                if (dist[next] > dist[loc] + 1)
                {
                    dist[next] = dist[loc] + 1;
                    bfs.push(next);
                }
            }
        }
        cached_shortest_distances[agent.id] = std::move(dist);
    }
    updateRecordedCost();
    iteration_stats.emplace_back((int)agents.size(), sum_of_costs, 0, "LNSW-init");
    initial_sum_of_costs = sum_of_costs;
    verifyIncrementalState("initialization");

    return true;
}

WeightConflict LNSW::selectConflict()
{
    size_t total = getConflictCount();
    assert(total > 0);
    size_t idx = rand() % total;
    if (idx < table.vertex_conflicts.size())
    {
        auto it = table.vertex_conflicts.begin();
        std::advance(it, idx);
        if (screen > 2)
        {
            cout << "[LNSW][Select] Conflict chosen:" << endl;
            logConflictDetail(it->second);
        }
        return it->second;
    }
    idx -= table.vertex_conflicts.size();
    if (idx < table.edge_conflicts.size())
    {
        auto it = table.edge_conflicts.begin();
        std::advance(it, idx);
        if (screen > 2)
        {
            cout << "[LNSW][Select] Conflict chosen:" << endl;
            logConflictDetail(it->second);
        }
        return it->second;
    }
    idx -= table.edge_conflicts.size();
    auto it = table.goal_conflicts.begin();
    std::advance(it, idx);
    if (screen > 2)
    {
        cout << "[LNSW][Select] Conflict chosen:" << endl;
        logConflictDetail(it->second);
    }
    return it->second;
}

vector<int> LNSW::getConflictAgents(const WeightConflict& conflict) const
{
    if (conflict.type == WeightConflict::Type::Vertex)
    {
        auto it = table.vertex_table.find(conflict.vertex);
        return getVectorAgent(it->second.agents);
    }
    if (conflict.type == WeightConflict::Type::Edge)
    {
        auto it = table.edge_table.find(conflict.edge);
        return getVectorAgent(it->second.agents);
    }
    auto gt = table.goal_table.find(conflict.goal);
    auto result = getUniqueAgent(gt->second.agent_times);
    int owner = goal_owner_map[conflict.goal.location];
    result.push_back(owner);
    return result;
}

vector<int> LNSW::getVectorAgent(const std::unordered_set<int>& agents) const
{
    return std::vector<int>(agents.begin(), agents.end());
}

vector<int> LNSW::getUniqueAgent(const AgentTimeNodes& agent_times) const
{
    std::set<int> agents;
    for (const auto& at : agent_times)
        agents.insert(at.agent_id);
    return std::vector<int>(agents.begin(), agents.end());
}

WeightAStar::PlanMode LNSW::determinePlanMode(int agent_id, const WeightConflict* conflict,
                                              GoalKey& goal_key, bool& has_goal) const
{
    has_goal = false;
    if (beam_width <= 0)
        return WeightAStar::PlanMode::DefaultAStar;
    if (conflict == nullptr || conflict->type != WeightConflict::Type::Goal)
        return WeightAStar::PlanMode::DefaultAStar;
    if (table.hard_goal_markers.find(conflict->goal) == table.hard_goal_markers.end())
        return WeightAStar::PlanMode::DefaultAStar;

    has_goal = true;
    goal_key = conflict->goal;
    int owner = goal_owner_map[conflict->goal.location];
    if (owner == agent_id)
        return WeightAStar::PlanMode::HardGoalOwner;
    return WeightAStar::PlanMode::HardGoalBlocker;
}

const vector<double>* LNSW::getDynamicHeuristic(int agent_id, const GoalKey& goal_key)
{
    if (agent_id < 0 || agent_id >= static_cast<int>(dynamic_heuristic_cache.size()))
        return nullptr;
    auto& cache = dynamic_heuristic_cache[agent_id];
    bool valid = cache.valid && cache.cached_goal == goal_key;

    if (!valid)
    {
        computeDynamicHeuristicValues(agent_id, cache.values);
        cache.cached_goal = goal_key;
        cache.valid = !cache.values.empty();
    }
    if (!cache.valid || cache.values.empty())
        return nullptr;
    return &cache.values;
}

void LNSW::computeDynamicHeuristicValues(int agent_id, vector<double>& buffer) const
{
    buffer.assign(instance.map_size, std::numeric_limits<double>::infinity());
    const int INF_DIST = std::numeric_limits<int>::max();
    auto* solver = agents[agent_id].solver;
    if (agent_id < 0 || agent_id >= static_cast<int>(cached_shortest_distances.size()))
        return;
    if (cached_shortest_distances[agent_id].empty())
        return;
    const auto& start_dist = cached_shortest_distances[agent_id];

    using PQNode = pair<double, int>;
    std::priority_queue<PQNode, vector<PQNode>, std::greater<PQNode>> open;
    buffer[solver->goal_location] = 0;
    open.emplace(0.0, solver->goal_location);
    while (!open.empty())
    {
        auto node = open.top();
        open.pop();
        double cost = node.first;
        int loc = node.second;
        if (cost > buffer[loc] + 1e-9)
            continue;
        auto neighbors = instance.getNeighbors(loc);
        double edge_cost = 1;
        GoalKey entry({loc});
        if (table.hard_goal_markers.find(entry) != table.hard_goal_markers.end())
        {
            auto goal_entry = table.goal_table.find(entry);
            double penalty = goal_entry->second.penalty;
            int owner_time = goal_entry->second.goal_time;
            if (owner_time < 0)
            {
                int owner = goal_owner_map[loc];
                owner_time = last_arrival_time[owner];
            }
            int agent_time = start_dist[loc];
            if (static_cast<double>(agent_time) > owner_time)
            {
                edge_cost += penalty;
            }
        }
        for (int next : neighbors)
        {
            double next_cost = cost + edge_cost;
            if (next_cost + 1e-9 < buffer[next])
            {
                buffer[next] = next_cost;
                open.emplace(next_cost, next);
            }
        }
    }
}

void LNSW::checkHardGoal(const GoalKey& goal_key, const vector<int>& conflicted_agents)
{
    auto it = table.goal_table.find(goal_key);
    double current_penalty = it->second.penalty;
    bool threshold_hit = goal_penalty_threshold >= 0 && current_penalty >= goal_penalty_threshold;
    if (threshold_hit)
    {
        int goal_loc = goal_key.location;
        int owner = goal_owner_map[goal_loc];
        double owner_heur = agents[owner].solver->my_heuristic[agents[owner].solver->start_location];
        double max_delta = 0;
        for (int agent_id : conflicted_agents)
        {
            if (agent_id == owner)
                continue;
            double blocker_heur = agents[agent_id].solver->my_heuristic[agents[agent_id].solver->start_location];
            max_delta = std::max(max_delta, blocker_heur - owner_heur);
        }
        it->second.penalty = std::max(max_delta, current_penalty);
        table.hard_goal_markers[goal_key] = true;
    }
}

void LNSW::collectConflictingAgents(std::vector<char>& conflict_mask) const
{
    conflict_mask.assign(agents.size(), false);
    for (const auto& kv : table.vertex_conflicts)
    {
        auto it = table.vertex_table.find(kv.first);
        if (it == table.vertex_table.end())
            continue;
        for (int aid : it->second.agents)
            conflict_mask[aid] = true;
    }
    for (const auto& kv : table.edge_conflicts)
    {
        auto it = table.edge_table.find(kv.first);
        if (it == table.edge_table.end())
            continue;
        for (int aid : it->second.agents)
            conflict_mask[aid] = true;
    }
    for (const auto& kv : table.goal_conflicts)
    {
        auto it = table.goal_table.find(kv.first);
        if (it == table.goal_table.end())
            continue;
        for (const auto& at : it->second.agent_times)
            conflict_mask[at.agent_id] = true;
    }
}

void LNSW::removeAgents(const vector<int>& agent_ids)
{
    for (int agent_id : agent_ids)
    {
        if (screen > 3) {
            cout << "[LNSW][Debug] Removing agent " << agent_id << endl;
        }
        const auto old_path = agents[agent_id].path;
        if (old_path.empty())
            continue;
        path_cost_sum -= agents[agent_id].path_cost;
        agents[agent_id].weighted_cost = 0;
        agents[agent_id].path_cost = 0;
        table.erasePath(agent_id, old_path);
        agents[agent_id].path.clear();
        total_weighted_cost = path_cost_sum + table.conflict_penalty;
    }
}

bool LNSW::insertAgentPath(int agent_id, const Path& path)
{
    if (path.empty())
        return false;

    double weighted_cost = agents[agent_id].solver->getLastPlanCost();
    int path_cost = getPathCost(path);
    agents[agent_id].path = path;
    agents[agent_id].weighted_cost = weighted_cost;
    agents[agent_id].path_cost = path_cost;
    last_arrival_time[agent_id] = path_cost;
    table.insertPath(agent_id, path);
    total_weighted_cost += weighted_cost;
    path_cost_sum += path_cost;

    if (screen >= 3) {
        cout << "[LNSW][Debug] Inserted path for agent " << agent_id
             << " with path cost = " << path_cost
             << ", weighted cost = " << weighted_cost << endl;
    }

    penaltyCheck();

    return true;
}

void LNSW::applyPenaltyPerturbation()
{
    constexpr double perturbation_scale = 1.4;
    constexpr double replanning_ratio = 0.3;

    base_penalty *= perturbation_scale;
    penalty_delta *= perturbation_scale;
    table.scaleCosts(perturbation_scale);
    total_weighted_cost = path_cost_sum + table.conflict_penalty;
    updateRecordedCost();
    if (screen >= 1)
    {
        cout << "[LNSW][Perturb] Scaled resource costs and penalty delta by "
             << perturbation_scale << "; conflict penalty now = "
             << table.conflict_penalty << ", penalty delta = " << penalty_delta
             << endl;
    }

    std::unordered_set<int> conflict_agents;
    auto collect_agents = [&](const auto& conflicts)
    {
        for (const auto& entry : conflicts)
        {
            const auto& conflict = entry.second;
            auto agents = getConflictAgents(conflict);
            conflict_agents.insert(agents.begin(), agents.end());
        }
    };
    collect_agents(table.vertex_conflicts);
    collect_agents(table.edge_conflicts);
    collect_agents(table.goal_conflicts);

    if (!conflict_agents.empty())
    {
        vector<int> agent_list(conflict_agents.begin(), conflict_agents.end());
        size_t select_count = static_cast<size_t>(
            std::ceil(agent_list.size() * replanning_ratio));
        if (select_count == 0)
            select_count = 1;
        if (select_count > agent_list.size())
            select_count = agent_list.size();
        std::random_shuffle(agent_list.begin(), agent_list.end());
        agent_list.resize(select_count);

        if (screen >= 1)
        {
            cout << "[LNSW][Perturb] Replanning selected agents (" << agent_list.size()
                 << " of " << conflict_agents.size() << ")" << endl;
        }

        removeAgents(agent_list);
        if (!replanAgents(agent_list))
        {
            cerr << "[LNSW][Perturb] Failed to replan selected agents after cost scaling."
                 << endl;
        }
        else
        {
            best_conflict_count = std::min(best_conflict_count, getConflictCount());
        }
    }

    total_weighted_cost = path_cost_sum + table.conflict_penalty;
    updateRecordedCost();
    if (screen >= 1)
    {
        cout << "[LNSW][Perturb] Base penalty now " << base_penalty
             << "; replanned ratio = " << replanning_ratio << endl;
    }
}

bool LNSW::replanAgents(const vector<int>& agent_ids, const WeightConflict* conflict)
{
    auto shuffled = agent_ids;
    std::random_shuffle(shuffled.begin(), shuffled.end());
    for (int agent_id : shuffled)
    {
        GoalKey plan_goal;
        bool has_goal = false;
        auto mode = determinePlanMode(agent_id, conflict, plan_goal, has_goal);
        const vector<double>* heuristic = nullptr;
        if (mode == WeightAStar::PlanMode::HardGoalBlocker && has_goal)
            heuristic = getDynamicHeuristic(agent_id, plan_goal);
        auto path = agents[agent_id].solver->findWeightedPath(mode, heuristic);
        if (path.empty())
            return false;
        insertAgentPath(agent_id, path);
    }
    updateRecordedCost();
    return true;
}

bool LNSW::penaltyCheck() const
{
    if (screen < 4) return true;
    if (fabs(table.conflict_penalty - computePenaltyCost()) > 1e-6) {
        cerr << "[LNSW][Error] Conflict penalty mismatch: "
             << table.conflict_penalty << "(table) != " << computePenaltyCost() << endl;
        return false;
    }
    cout << "[LNSW][Debug] Penalty check pass , penalty : " << table.conflict_penalty << endl;
    return true;
}

LNSW::StageResult LNSW::runPostLNSOptimization(double remaining_time, bool allow_conflicts,
                                               const std::vector<char>* frozen_mask,
                                               const std::string& label)
{
    StageResult result;
    result.label = label;
    result.cost_before = sum_of_costs;
    result.delay_before = path_cost_sum - sum_of_distances;
    result.conflicts_before = getConflictCount();
    result.cost_after = result.cost_before;
    result.delay_after = result.delay_before;
    result.conflicts_after = result.conflicts_before;
    if (remaining_time <= 1e-4)
    {
        result.note = "no remaining time";
        return result;
    }
    result.triggered = true;

    vector<Path> seed_paths;
    getCurrentPaths(seed_paths);

    LNS post_lns(instance, remaining_time,
                 lns_cfg.init_algo, lns_cfg.replan_algo, lns_cfg.destroy_strategy,
                 lns_cfg.neighbor_size, lns_cfg.max_iterations,
                 lns_cfg.init_lns, lns_cfg.init_destroy_strategy,
                 lns_cfg.use_sipp, screen, PIBTPPS_option{});
    post_lns.setUniformNeighborMode(lns_cfg.uniform_neighbor);
    post_lns.setTabuDiscount(lns_cfg.tabu_discount);
    if (lns_cfg.replan_time_limit > 0)
        post_lns.setReplanTimeLimit(lns_cfg.replan_time_limit);
    bool skip_initial = !allow_conflicts; // fallback needs rebuild; post-LNS can reuse seed
    if (!post_lns.loadExternalSolution(seed_paths, label, skip_initial, allow_conflicts))
    {
        result.note = "failed to import seed";
        return result;
    }
    if (frozen_mask != nullptr)
        post_lns.setFrozenAgents(*frozen_mask, true); // only freeze during seeding

    bool lns_succ = post_lns.run();
    result.runtime_used = post_lns.runtime;
    int previous_cost = sum_of_costs;

    vector<Path> replacement_paths;
    const vector<Path>* replacement_ptr = nullptr;
    bool accept_new_paths = lns_succ &&
                            (allow_conflicts ||
                             post_lns.sum_of_costs < previous_cost);
    if (accept_new_paths)
    {
        post_lns.validateSolution();
        replacement_paths.resize(post_lns.agents.size());
        for (size_t i = 0; i < post_lns.agents.size(); ++i)
            replacement_paths[i] = post_lns.agents[i].path;
        replacement_ptr = &replacement_paths;
        result.applied = true;
    }
    else
    {
        if (!lns_succ)
        {
            result.note = "LNS failed (failures=" + std::to_string(post_lns.num_of_failures) +
                          ", iterations=" + std::to_string(post_lns.iteration_stats.size()) + ")";
        }
        else
        {
            result.note = "no better solution";
        }
    }
    applyPostLNSResult(replacement_ptr, post_lns.sum_of_costs,
                       post_lns.runtime, post_lns.iteration_stats);
    result.cost_after = sum_of_costs;
    result.delay_after = path_cost_sum - sum_of_distances;
    result.conflicts_after = getConflictCount();
    return result;
}

int LNSW::computeSolutionCost() const
{
    int total = 0;
    for (const auto& agent : agents)
        total += getPathCost(agent.path);
    return total;
}

int LNSW::getPathCost(const Path& path) const
{
    if (path.empty())
        return 0;
    return (int)path.size() - 1;
}

double LNSW::computePenaltyCost() const
{
    double penalty = total_weighted_cost - static_cast<double>(path_cost_sum);
    return std::max(0.0, penalty);
}

void LNSW::logConflictSnapshot(size_t limit) const
{
    size_t total = getConflictCount();
    if (total == 0 || total > limit)
        return;

    cout << "[LNSW][Conflicts] remaining = " << total << ", showing all" << endl;

    size_t printed = 0;
    for (const auto& entry : table.vertex_conflicts)
    {
        logConflictDetail(entry.second);
        if (++printed >= limit)
            return;
    }
    for (const auto& entry : table.edge_conflicts)
    {
        logConflictDetail(entry.second);
        if (++printed >= limit)
            return;
    }
    for (const auto& entry : table.goal_conflicts)
    {
        logConflictDetail(entry.second);
        if (++printed >= limit)
            return;
    }
}

void LNSW::logConflictDetail(const WeightConflict& conflict) const
{
    auto printAgents = [](const vector<int>& agents)
    {
        for (size_t i = 0; i < agents.size(); ++i)
        {
            cout << agents[i];
            if (i + 1 < agents.size())
                cout << ",";
        }
    };

    if (conflict.type == WeightConflict::Type::Vertex)
    {
        auto agents = table.getVertexAgents(conflict.vertex.location, conflict.vertex.timestep);
        double penalty = 0;
        auto vt = table.vertex_table.find(conflict.vertex);
        if (vt != table.vertex_table.end())
            penalty = vt->second.penalty;
        cout << "  vertex (" << conflict.vertex.location << ", t=" << conflict.vertex.timestep
             << ") agents=";
        printAgents(agents);
        cout << ", penalty=" << penalty << endl;
        return;
    }
    if (conflict.type == WeightConflict::Type::Edge)
    {
        auto agents = table.getEdgeAgents(conflict.edge.from, conflict.edge.to, conflict.edge.timestep);
        double penalty = 0;
        auto et = table.edge_table.find(conflict.edge);
        if (et != table.edge_table.end())
            penalty = et->second.penalty;
        cout << "  edge (" << conflict.edge.from << "->" << conflict.edge.to
             << ", t=" << conflict.edge.timestep << ") agents=";
        printAgents(agents);
        cout << ", penalty=" << penalty << endl;
        return;
    }
    int goal_time = -1;
    double penalty = 0;
    auto gt = table.goal_table.find(conflict.goal);
    if (gt != table.goal_table.end())
    {
        goal_time = gt->second.goal_time;
        penalty = gt->second.penalty;
    }
    auto agents = table.getGoalAgents(conflict.goal.location, goal_time);
    if (agents.empty())
        return;
    bool is_hard = table.hard_goal_markers.find(conflict.goal) != table.hard_goal_markers.end();
    cout << "  " << (is_hard ? "hard goal" : "goal") << " (" << conflict.goal.location
         << ", t>= " << goal_time << ") agents=";
    printAgents(agents);
    cout << ", penalty=" << penalty << endl;
}

void LNSW::addPenalty(const WeightConflict& conflict, const vector<int>& conflicted_agents)
{
    auto log_penalty = [&](const string& target, double penalty_value)
    {
        if (screen > 3)
        {
            cout << "[LNSW][Debug] Selected conflict: +" << penalty_delta << " penalty on "
                 << target << ", new penalty = " << penalty_value << endl;
        }
    };

    if (conflict.type == WeightConflict::Type::Vertex)
    {
        table.addPenalty(conflict.vertex, penalty_delta);
        if (screen > 3)
        {
            double value = 0;
            auto it = table.vertex_table.find(conflict.vertex);
            if (it != table.vertex_table.end())
                value = it->second.penalty;
            log_penalty("vertex (" + std::to_string(conflict.vertex.location) + ", t=" +
                        std::to_string(conflict.vertex.timestep) + ")", value);
        }
    }
    else if (conflict.type == WeightConflict::Type::Edge)
    {
        table.addPenalty(conflict.edge, penalty_delta);
        if (screen > 3)
        {
            double value = 0;
            auto it = table.edge_table.find(conflict.edge);
            if (it != table.edge_table.end())
                value = it->second.penalty;
            log_penalty("edge (" + std::to_string(conflict.edge.from) + "->" +
                        std::to_string(conflict.edge.to) + ", t=" +
                        std::to_string(conflict.edge.timestep) + ")", value);
        }
    }
    else
    {
        table.addPenalty(conflict.goal, penalty_delta);
        if (screen > 3)
        {
            double value = 0;
            auto it = table.goal_table.find(conflict.goal);
            if (it != table.goal_table.end())
                value = it->second.penalty;
            log_penalty("goal (" + std::to_string(conflict.goal.location) + ")", value);
        }
        checkHardGoal(conflict.goal, conflicted_agents);
    }
}

bool LNSW::run()
{
    start_time = Time::now();
    auto printSummary = [&]()
    {
        double penalty_cost = computePenaltyCost();
        double total_cost = total_weighted_cost;
        cout << "[LNSW][RESULT] runtime = " << runtime
             << ", iterations = " << iteration_stats.size()
             << ", remaining conflicts = " << getConflictCount()
             << ", solution cost = " << total_cost
             << " (path = " << path_cost_sum << ", penalty = " << penalty_cost << ")"
             << ", final delay = " << path_cost_sum - sum_of_distances
             << ", initial solution cost = " << initial_sum_of_costs
             << ", failed iterations = " << num_of_failures << endl;
    };
    if (!initializeSolutions())
    {
        cerr << "LNSW failed to find an initial solution." << endl;
        return false;
    }
    current_iteration = 0;

    initial_solution_runtime = ((fsec)(Time::now() - start_time)).count();
    runtime = initial_solution_runtime;
    if (!iteration_stats.empty())
        iteration_stats.front().runtime = runtime;
    if (screen >= 1)
    {
        double penalty_cost = computePenaltyCost();
        cout << "[LNSW] Initial solution cost = " << total_weighted_cost
             << " (path = " << path_cost_sum << ", penalty = " << penalty_cost << ")"
             << ", runtime = " << initial_solution_runtime << endl;
    }

    int weighted_cost_start = sum_of_costs;
    int weighted_delay_start = path_cost_sum - sum_of_distances;
    size_t weighted_conflicts_start = getConflictCount();
    double weighted_runtime_start = runtime;

    best_conflict_count = getConflictCount();
    stagnant_iterations = 0;

    while (getConflictCount() > 0 && ((fsec)(Time::now() - start_time)).count() < time_limit)
    {
        double elapsed_now = ((fsec)(Time::now() - start_time)).count();
        if (fallback_enabled && elapsed_now >= time_limit * fallback_ratio)
        {
            if (screen >= 1)
                cout << "[LNSW] Reserved " << (time_limit - elapsed_now)
                     << " seconds for LNS fallback; stopping weighted search with "
                     << getConflictCount() << " conflicts." << endl;
            break;
        }
        if (max_iterations >= 0 && current_iteration >= max_iterations)
            break;

        auto conflict = selectConflict();
        auto agents_in_conflict = getConflictAgents(conflict);
        removeAgents(agents_in_conflict);

        addPenalty(conflict, agents_in_conflict);


        const WeightConflict* conflict_ptr =
                (conflict.type == WeightConflict::Type::Goal) ? &conflict : nullptr;
        if (!replanAgents(agents_in_conflict, conflict_ptr))
        {
            cerr << "[LNSW][Error] LNSW failed to replan agents." << endl;
            runtime = ((fsec)(Time::now() - start_time)).count();
            printSummary();
            return false;
        }
        runtime = ((fsec)(Time::now() - start_time)).count();
        size_t remaining_conflicts = getConflictCount();
        iteration_stats.emplace_back((int)agents_in_conflict.size(), sum_of_costs, runtime, "LNSW-step",
                                     0, (int)remaining_conflicts);
        verifyIncrementalState("iteration " + std::to_string(iteration_stats.size() - 1));
        
        penaltyCheck();
        
        if (screen >= 1 && (iteration_stats.size() % 10 == 0 || screen >= 3))
        {
            double penalty_cost = computePenaltyCost();
            cout << "[LNSW] Iteration " << iteration_stats.size() << ", "
                 << "remaining conflicts = " << remaining_conflicts << ", "
                 << "solution cost = " << total_weighted_cost
                 << " (path = " << path_cost_sum << ", penalty = " << penalty_cost << ")";
            if (screen >= 2 && remaining_conflicts > 0)
            {
                double total = static_cast<double>(remaining_conflicts);
                double vertex_ratio = table.vertex_conflicts.size() * 100.0 / total;
                double edge_ratio = table.edge_conflicts.size() * 100.0 / total;
                double goal_ratio = table.goal_conflicts.size() * 100.0 / total;
                cout << ", mix: vertex=" << vertex_ratio << "%, edge=" << edge_ratio
                     << "%, goal=" << goal_ratio << "%";
            }
            cout << endl;
            if (screen >= 3)
            {
                logConflictSnapshot(6);
            }
        }
        if (penalty_perturbation_interval > 0 && remaining_conflicts > 0)
        {
            if (remaining_conflicts < best_conflict_count)
            {
                best_conflict_count = remaining_conflicts;
                stagnant_iterations = 0;
            }
            else
            {
                stagnant_iterations++;
                if (stagnant_iterations >= penalty_perturbation_interval && 
                    (remaining_conflicts >= best_conflict_count + max(10.0, best_conflict_count * 0.2) || 
                    stagnant_iterations >= 3 * penalty_perturbation_interval))
                {
                    applyPenaltyPerturbation();
                    stagnant_iterations = 0;
                    best_conflict_count = remaining_conflicts;
                }
            }
        }
        current_iteration++;
    }

    runtime = ((fsec)(Time::now() - start_time)).count();
    StageResult weighted_stage;
    weighted_stage.label = "weighted-search";
    weighted_stage.triggered = true;
    weighted_stage.cost_before = weighted_cost_start;
    weighted_stage.cost_after = sum_of_costs;
    weighted_stage.delay_before = weighted_delay_start;
    weighted_stage.delay_after = path_cost_sum - sum_of_distances;
    weighted_stage.conflicts_before = weighted_conflicts_start;
    weighted_stage.conflicts_after = getConflictCount();
    weighted_stage.runtime_used = runtime - weighted_runtime_start;
    logStageSummary(weighted_stage);

    bool solved = (getConflictCount() == 0);
    double remaining_time = time_limit - runtime;

    StageResult fallback_stage;
    if (!solved)
    {
        if (!fallback_enabled)
            fallback_stage = makeSkippedStage("fallback", "disabled");
        else if (remaining_time <= 1e-4)
            fallback_stage = makeSkippedStage("fallback", "no remaining time");
        else
        {
            vector<char> conflict_mask;
            collectConflictingAgents(conflict_mask);
            vector<char> frozen(conflict_mask.size(), true);
            for (size_t i = 0; i < conflict_mask.size(); ++i)
                frozen[i] = !conflict_mask[i];
            fallback_stage = runPostLNSOptimization(remaining_time, true, &frozen, "fallback");
        }
        logStageSummary(fallback_stage);
        if (fallback_stage.triggered)
            solved = (fallback_stage.conflicts_after == 0);
        runtime = ((fsec)(Time::now() - start_time)).count();
        if (runtime > time_limit)
            runtime = time_limit;
        remaining_time = max(0.0, time_limit - runtime);
    }

    StageResult post_stage;
    if (!post_lns_enabled)
    {
        post_stage = makeSkippedStage("post-LNS", "disabled");
    }
    else if (!solved)
    {
        post_stage = makeSkippedStage("post-LNS", "no feasible solution");
    }
    else if (remaining_time <= 1e-4)
    {
        post_stage = makeSkippedStage("post-LNS", "no remaining time");
    }
    else
    {
        post_stage = runPostLNSOptimization(remaining_time, false, nullptr, "post-LNS");
        if (post_stage.triggered && post_stage.conflicts_after == 0)
            solved = true;
    }
    logStageSummary(post_stage);
    runtime = ((fsec)(Time::now() - start_time)).count();
    if (runtime > time_limit)
        runtime = time_limit;

    printSummary();
    if (getConflictCount() == 0)
    {
        if (screen >= 1)
        {
            double penalty_cost = computePenaltyCost();
            int final_delay = path_cost_sum - sum_of_distances;
            cout << "LNSW converged with cost " << total_weighted_cost
                 << " (path = " << path_cost_sum << ", penalty = " << penalty_cost
                 << ", delay = " << final_delay << ")" << endl;
        }
        return true;
    }

    double penalty_cost = computePenaltyCost();
    int final_delay = path_cost_sum - sum_of_distances;
    cout << "LNSW stopped with remaining conflicts = " << getConflictCount()
         << ", cost = " << total_weighted_cost
         << " (path = " << path_cost_sum << ", penalty = " << penalty_cost
         << ", delay = " << final_delay << ")" << endl;
    return false;
}

bool LNSW::validatePathsForLogging() const
{
    vector<Path*> path_ptrs;
    path_ptrs.reserve(agents.size());
    for (const auto& agent : agents)
        path_ptrs.push_back(const_cast<Path*>(&agent.path));
    return instance.validateSolution(path_ptrs, sum_of_costs, 0);
}

LNSW::StageResult LNSW::makeSkippedStage(const string& label, const string& reason) const
{
    StageResult info;
    info.label = label;
    info.note = reason;
    info.cost_before = info.cost_after = sum_of_costs;
    info.delay_before = info.delay_after = path_cost_sum - sum_of_distances;
    info.conflicts_before = info.conflicts_after = getConflictCount();
    return info;
}

void LNSW::logStageSummary(const StageResult& stage)
{
    if (screen <= 0)
        return;
    cout << "[LNSW] Stage " << stage.label;
    if (!stage.triggered)
    {
        cout << " skipped";
        if (!stage.note.empty())
            cout << " (" << stage.note << ")";
        cout << endl;
        return;
    }
    auto deltaCost = stage.cost_after - stage.cost_before;
    auto deltaDelay = stage.delay_after - stage.delay_before;
    cout << " finished: runtime +" << stage.runtime_used
         << "s, cost " << stage.cost_before << " -> " << stage.cost_after
         << " (Δ" << deltaCost << "), delay " << stage.delay_before
         << " -> " << stage.delay_after << " (Δ" << deltaDelay << ")"
         << ", conflicts " << stage.conflicts_before << " -> " << stage.conflicts_after;
    string valid_str;
    if (stage.conflicts_after == 0)
    {
        if (screen > 1)
        {
            bool ok = validatePathsForLogging();
            valid_str = ok ? "yes (checked)" : "no";
        }
        else
            valid_str = "yes (conflicts=0)";
    }
    else
        valid_str = "no (remaining conflicts)";
    cout << ", valid = " << valid_str;
    if (!stage.note.empty())
        cout << ", note: " << stage.note;
    cout << endl;
}

void LNSW::getCurrentPaths(vector<Path>& out_paths) const
{
    out_paths.resize(agents.size());
    for (size_t i = 0; i < agents.size(); ++i)
        out_paths[i] = agents[i].path;
}

void LNSW::applyPostLNSResult(const vector<Path>* new_paths, int new_sum_of_costs,
                              double extra_runtime, const list<IterationStats>& post_iterations)
{
    double offset = runtime;
    runtime += extra_runtime;
    for (const auto& entry : post_iterations)
    {
        string label = "post-" + entry.algorithm;
        iteration_stats.emplace_back(entry.num_of_agents, entry.sum_of_costs,
                                     entry.runtime + offset, label,
                                     entry.sum_of_costs_lowerbound, entry.num_of_colliding_pairs);
    }

    if (new_paths == nullptr)
        return;
    if (new_paths->size() != agents.size())
        return;

    table.reset();
    int tracked_cost = 0;
    for (size_t i = 0; i < agents.size(); ++i)
    {
        agents[i].path = (*new_paths)[i];
        agents[i].path_cost = getPathCost(agents[i].path);
        agents[i].weighted_cost = agents[i].path_cost;
        last_arrival_time[i] = agents[i].path_cost;
        if (!agents[i].path.empty())
            table.insertPath(agents[i].id, agents[i].path);
        tracked_cost += agents[i].path_cost;
    }
    if (new_sum_of_costs >= 0 && new_sum_of_costs != tracked_cost && screen >= 2)
    {
        cout << "[LNSW] Post-LNS cost mismatch (reported = " << new_sum_of_costs
             << ", recomputed = " << tracked_cost << ")" << endl;
    }
    sum_of_costs = tracked_cost;
    path_cost_sum = tracked_cost;
    total_weighted_cost = tracked_cost;
}

void LNSW::writePathsToFile(const string& file_name) const
{
    vector<Path*> path_ptrs;
    path_ptrs.reserve(agents.size());
    for (const auto& agent : agents)
        path_ptrs.push_back(const_cast<Path*>(&agent.path));
    instance.savePaths(file_name, path_ptrs);
}

void LNSW::validateSolution() const
{
    int sum = 0;
    for (const auto& agent1 : agents)
    {
        if (agent1.path.empty())
        {
            cerr << "[LNSW][Check] No solution for agent " << agent1.id << endl;
            exit(-1);
        }
        if (agent1.solver->start_location != agent1.path.front().location)
        {
            cerr << "[LNSW][Check] Agent " << agent1.id << " starts at "
                 << agent1.path.front().location << " instead of "
                 << agent1.solver->start_location << endl;
            exit(-1);
        }
        if (agent1.solver->goal_location != agent1.path.back().location)
        {
            cerr << "[LNSW][Check] Agent " << agent1.id << " ends at "
                 << agent1.path.back().location << " instead of "
                 << agent1.solver->goal_location << endl;
            exit(-1);
        }
        for (int t = 1; t < (int)agent1.path.size(); t++)
        {
            if (!instance.validMove(agent1.path[t - 1].location, agent1.path[t].location))
            {
                cerr << "[LNSW][Check] Agent " << agent1.id << " jumps from "
                     << agent1.path[t - 1].location << " to " << agent1.path[t].location
                     << " between timesteps " << t - 1 << " and " << t << endl;
                exit(-1);
            }
        }
        sum += (int)agent1.path.size() - 1;

        for (const auto& agent2 : agents)
        {
            if (agent1.id >= agent2.id || agent2.path.empty())
                continue;
            const auto& short_agent = agent1.path.size() <= agent2.path.size() ? agent1 : agent2;
            const auto& long_agent = agent1.path.size() <= agent2.path.size() ? agent2 : agent1;
            int t = 1;
            for (; t < (int)short_agent.path.size(); t++)
            {
                if (short_agent.path[t].location == long_agent.path[t].location)
                {
                    cerr << "[LNSW][Check] Vertex conflict between agents "
                         << short_agent.id << " and " << long_agent.id
                         << " at location " << short_agent.path[t].location
                         << " at timestep " << t << endl;
                    exit(-1);
                }
                if (short_agent.path[t].location == long_agent.path[t - 1].location &&
                    short_agent.path[t - 1].location == long_agent.path[t].location)
                {
                    cerr << "[LNSW][Check] Edge conflict between agents "
                         << short_agent.id << " and " << long_agent.id
                         << " on edge (" << short_agent.path[t - 1].location << ","
                         << short_agent.path[t].location << ") at timestep " << t << endl;
                    exit(-1);
                }
            }
            int target = short_agent.path.back().location;
            for (; t < (int)long_agent.path.size(); t++)
            {
                if (long_agent.path[t].location == target)
                {
                    cerr << "[LNSW][Check] Target conflict: agent " << long_agent.id
                         << " enters agent " << short_agent.id << "'s goal " << target
                         << " at timestep " << t << endl;
                    exit(-1);
                }
            }
        }
    }
    if (path_cost_sum != sum)
    {
        cerr << "[LNSW][Check] Path cost mismatch: expected "
             << path_cost_sum << ", computed " << sum << endl;
        exit(-1);
    }
    cout << "[LNSW][Check] No vertex/edge/target conflicts detected (path cost = "
         << sum << ")" << endl;
}

void LNSW::writeIterStatsToFile(const string& file_name) const
{
    if (iteration_stats.size() <= 0)
        return;
    std::ofstream output;
    output.open(file_name);
    output << "num of agents," << "sum of costs," << "runtime," << "remaining conflicts," << "algorithm" << std::endl;
    for (const auto& data : iteration_stats)
    {
        output << data.num_of_agents << "," << data.sum_of_costs << "," << data.runtime << "," << data.num_of_colliding_pairs << "," << data.algorithm << std::endl;
    }
    output.close();
}

void LNSW::writeResultToFile(const string& file_name) const
{
    std::ifstream infile(file_name);
    bool exist = infile.good();
    infile.close();
    if (!exist)
    {
        std::ofstream heads(file_name);
        heads << "solver," << "sum_of_costs," << "runtime," << "final_delay," << "success" << std::endl;
        heads.close();
    }
    bool success = (getConflictCount() == 0);
    std::ofstream stats(file_name, std::ios::app);
    stats << getSolverName() << "," << total_weighted_cost << "," << runtime << ","
          << (path_cost_sum - sum_of_distances) << "," << (success ? 1 : 0) << std::endl;
    stats.close();
}

size_t LNSW::getConflictCount() const
{
    return table.vertex_conflicts.size() + table.edge_conflicts.size() + table.goal_conflicts.size();
}

void LNSW::updateRecordedCost()
{
    sum_of_costs = (int)std::lround(total_weighted_cost);
}

void LNSW::verifyIncrementalState(const string& context) const
{
    if (screen < 2)
        return;

    auto fail = [&](const string& message)
    {
        cerr << "[LNSW][Verify] " << message << " during " << context << endl;
        exit(-1);
    };

    int recomputed_cost = computeSolutionCost();
    if (recomputed_cost != path_cost_sum)
    {
        fail("Path cost mismatch (tracked = " + std::to_string(path_cost_sum) +
             ", recomputed = " + std::to_string(recomputed_cost) + ")");
    }

    unordered_set<TimeStepKey, TimeStepKeyHasher> expected_vertices;
    double vertex_penalty_sum = 0;
    for (const auto& entry : table.vertex_table)
    {
        auto agent_count = entry.second.agents.size();
        if (agent_count > 1)
        {
            double penalty = (entry.second.penalty + base_penalty) * (agent_count - 1);
            vertex_penalty_sum += penalty;
            expected_vertices.insert(entry.first);
        }
    }

    unordered_set<EdgeKey, EdgeKeyHasher> expected_edges;
    double edge_penalty_sum = 0;
    for (const auto& entry : table.edge_table)
    {
        auto agent_count = entry.second.agents.size();
        if (agent_count > 1)
        {
            double penalty = (entry.second.penalty + base_penalty) * (agent_count - 1);
            edge_penalty_sum += penalty;
            expected_edges.insert(entry.first);
        }
    }

    unordered_set<GoalKey, GoalKeyHasher> expected_goals;
    double goal_penalty_sum = 0;
    for (const auto& entry : table.goal_table)
    {
        auto agent_count = entry.second.agent_times.size();
        if (agent_count > 0)
        {
            double penalty = (entry.second.penalty + base_penalty) * agent_count;
            goal_penalty_sum += penalty;
            expected_goals.insert(entry.first);
        }
    }

    double tracked_penalty = computePenaltyCost();
    double conflict_penalty_sum = vertex_penalty_sum + edge_penalty_sum + goal_penalty_sum;
    if (std::fabs(tracked_penalty - conflict_penalty_sum) > 1e-6)
    {
        fail("Conflict penalty mismatch (tracked = " + std::to_string(tracked_penalty) +
             ", penalty = " + std::to_string(conflict_penalty_sum) + ")");
    }

    for (const auto& entry : table.vertex_conflicts)
    {
        auto it = expected_vertices.find(entry.first);
        if (it == expected_vertices.end())
        {
            fail("Unexpected vertex conflict at (" + std::to_string(entry.first.location) +
                 ", t=" + std::to_string(entry.first.timestep) + ")");
        }
        expected_vertices.erase(it);
    }
    if (!expected_vertices.empty())
    {
        const auto& key = *expected_vertices.begin();
        fail("Missing vertex conflict at (" + std::to_string(key.location) +
             ", t=" + std::to_string(key.timestep) + ")");
    }

    for (const auto& entry : table.edge_conflicts)
    {
        auto it = expected_edges.find(entry.first);
        if (it == expected_edges.end())
        {
            fail("Unexpected edge conflict at (" + std::to_string(entry.first.from) + "->"
                 + std::to_string(entry.first.to) + ", t=" + std::to_string(entry.first.timestep) + ")");
        }
        expected_edges.erase(it);
    }
    if (!expected_edges.empty())
    {
        const auto& key = *expected_edges.begin();
        fail("Missing edge conflict at (" + std::to_string(key.from) + "->"
             + std::to_string(key.to) + ", t=" + std::to_string(key.timestep) + ")");
    }

    for (const auto& entry : table.goal_conflicts)
    {
        auto it = expected_goals.find(entry.first);
        if (it == expected_goals.end())
        {
            fail("Unexpected goal conflict at location " + std::to_string(entry.first.location));
        }
        expected_goals.erase(it);
    }
    if (!expected_goals.empty())
    {
        const auto& key = *expected_goals.begin();
        fail("Missing goal conflict at location " + std::to_string(key.location));
    }
}
