#include "WeightAStar.h"
#include <queue>
#include <algorithm>
#include <limits>
#include <deque>

WeightAStar::WeightAStar(const Instance& instance, int agent, WeightTable& table, int max_timestep,
                         int screen, int beam_width) :
        SingleAgentSolver(instance, agent), table(table),
        max_timestep(max_timestep > 0 ? max_timestep : 1),
        agent_id(agent), screen(screen),
        default_beam_width(beam_width), active_beam_width(0),
        map_size(instance.map_size), use_override(false), heuristic_override(nullptr) {}

void WeightAStar::setHeuristicOverride(const vector<double>* heuristics)
{
    heuristic_override = heuristics;
    use_override = (heuristics != nullptr);
}

void WeightAStar::clearHeuristicOverride()
{
    heuristic_override = nullptr;
    use_override = false;
}

double WeightAStar::getHeuristic(int location) const
{
    if (use_override && heuristic_override != nullptr)
    {
        double val = (*heuristic_override)[location];
        if (std::isfinite(val))
            return val;
    }
    return (double)my_heuristic[location];
}

double WeightAStar::computeStepCost(int from, int to, int timestep) const
{
    double cost = 1.0;
    cost += table.getVertexPenalty(to, timestep);
    cost += table.getEdgePenalty(from, to, timestep);
    cost += table.getGoalPassPenalty(to, timestep);
    return cost;
}

Path WeightAStar::buildPath(Node* goal) const
{
    Path result;
    auto* curr = goal;
    while (curr != nullptr)
    {
        result.emplace_back(curr->location);
        curr = curr->parent;
    }
    std::reverse(result.begin(), result.end());
    return result;
}

Path WeightAStar::findWeightedPath(PlanMode mode, const vector<double>* heuristic)
{
    reset();
    configureForMode(mode, heuristic);
    Path path = active_beam_width > 0 ? runBeamSearch() : runAStar();
    if (path.empty())
        last_plan_cost = std::numeric_limits<double>::infinity();
    cleanupAfterSearch();
    return path;
}

Path WeightAStar::runAStar()
{
    Path result;
    std::priority_queue<Node*, std::vector<Node*>, CompareNode> open_list;
    unordered_map<TimeStepKey, double, TimeStepKeyHasher> best_cost_map;
    best_cost_map.reserve(max_timestep * 8);
    std::deque<Node> node_pool;
    if (screen > 3)
        std::cout << "[WeightAStar][Debug] agent=" << agent_id << " start=" << start_location
                  << " goal=" << goal_location << std::endl;

    node_pool.emplace_back(Node{start_location, 0, 0,
                                getHeuristic(start_location), nullptr});
    auto* start = &node_pool.back();
    open_list.push(start);
    TimeStepKey start_key{start_location, 0};
    best_cost_map[start_key] = 0;

    double best_goal_cost = std::numeric_limits<double>::infinity();
    while (!open_list.empty())
    {
        auto* curr = open_list.top();
        open_list.pop();
        if (curr->g + curr->h >= best_goal_cost - 1e-6)
            continue;
        if (curr->location == goal_location)
        {
            double hold_penalty = table.getGoalPenalty(goal_location, curr->timestep);
            double candidate_cost = curr->g + hold_penalty;
            if (candidate_cost < best_goal_cost - 1e-6)
            {
                best_goal_cost = candidate_cost;
                result = buildPath(curr);
                if (screen > 3)
                    std::cout << "[WeightAStar][Debug] goal reached t=" << curr->timestep
                              << " cost=" << best_goal_cost << " path_len=" << result.size() << std::endl;
            }
        }
        if (curr->timestep >= max_timestep)
            continue;

        const auto& neighbors = instance.getNeighborsWithSelf(curr->location);
        static int dbg = 0;
        if (screen > 3 && dbg < 10)
        {
            std::cout << "[WeightAStar][Debug] expand loc=" << curr->location
                      << " t=" << curr->timestep << " neighbors=" << neighbors.size() << std::endl;
            dbg++;
        }
        for (int next_location : neighbors)
        {
            int next_timestep = curr->timestep + 1;
            double step_cost = computeStepCost(curr->location, next_location, next_timestep);
            double next_g = curr->g + step_cost;
            double next_h = getHeuristic(next_location);
            if (next_g + next_h >= best_goal_cost - 1e-6)
                continue;
            TimeStepKey key{next_location, next_timestep};
            auto it = best_cost_map.find(key);
            if (it != best_cost_map.end() && next_g >= it->second - 1e-6)
                continue;
            node_pool.emplace_back(Node{next_location, next_timestep, next_g, next_h, curr});
            auto* next_node = &node_pool.back();
            open_list.push(next_node);
            best_cost_map[key] = next_g;
        }
    }
    if (!result.empty())
        last_plan_cost = best_goal_cost;
    return result;
}

Path WeightAStar::runBeamSearch()
{
    if (screen > 3)
        std::cout << "[WeightAStar][Debug] Beam search width=" << active_beam_width << std::endl;
    Path best_path;
    std::deque<Node> node_pool;
    unordered_map<TimeStepKey, double, TimeStepKeyHasher> best_cost_map;
    best_cost_map.reserve(max_timestep * 4);

    node_pool.emplace_back(Node{start_location, 0, 0,
                                getHeuristic(start_location), nullptr});
    auto* start = &node_pool.back();
    best_cost_map[{start_location, 0}] = 0;
    std::vector<Node*> curr_layer{start};
    double best_goal_cost = std::numeric_limits<double>::infinity();

    auto node_cmp = [](const Node* lhs, const Node* rhs)
    {
        double f1 = lhs->g + lhs->h;
        double f2 = rhs->g + rhs->h;
        if (fabs(f1 - f2) < 1e-6)
            return lhs->g < rhs->g;
        return f1 < f2;
    };

    while (!curr_layer.empty())
    {
        for (auto* node : curr_layer)
        {
            if (node->location != goal_location)
                continue;
            double hold_penalty = table.getGoalPenalty(goal_location, node->timestep);
            double candidate_cost = node->g + hold_penalty;
            if (candidate_cost < best_goal_cost - 1e-6)
            {
                best_goal_cost = candidate_cost;
                best_path = buildPath(node);
            }
        }
        if (curr_layer.front()->timestep >= max_timestep)
            break;

        std::vector<Node*> next_nodes;
        next_nodes.reserve(curr_layer.size() * 4);
        for (auto* curr : curr_layer)
        {
            if (curr->timestep >= max_timestep)
                continue;
            const auto& neighbors = instance.getNeighborsWithSelf(curr->location);
            for (int next_location : neighbors)
            {
                int next_timestep = curr->timestep + 1;
                double step_cost = computeStepCost(curr->location, next_location, next_timestep);
                double next_g = curr->g + step_cost;
                double next_h = getHeuristic(next_location);
                if (next_g + next_h >= best_goal_cost - 1e-6)
                    continue;
                TimeStepKey key{next_location, next_timestep};
                auto it = best_cost_map.find(key);
                if (it != best_cost_map.end() && next_g >= it->second - 1e-6)
                    continue;
                node_pool.emplace_back(Node{next_location, next_timestep, next_g, next_h, curr});
                auto* node_ptr = &node_pool.back();
                best_cost_map[key] = next_g;
                next_nodes.push_back(node_ptr);
            }
        }
        if (next_nodes.empty())
            break;

        if ((int)next_nodes.size() > active_beam_width)
        {
            std::nth_element(next_nodes.begin(), next_nodes.begin() + active_beam_width, next_nodes.end(),
                             node_cmp);
            next_nodes.resize(active_beam_width);
        }
        std::sort(next_nodes.begin(), next_nodes.end(), node_cmp);
        curr_layer.swap(next_nodes);
    }
    if (!best_path.empty())
        last_plan_cost = best_goal_cost;
    return best_path;
}

Path WeightAStar::findOptimalPath(const HLNode& node, const ConstraintTable& initial_constraints,
                                  const vector<Path*>& paths, int agent, int lower_bound)
{
    (void)node;
    (void)initial_constraints;
    (void)paths;
    (void)agent;
    (void)lower_bound;
    return findWeightedPath();
}

pair<Path, int> WeightAStar::findSuboptimalPath(const HLNode& node, const ConstraintTable& initial_constraints,
                                                const vector<Path*>& paths, int agent, int lowerbound, double w)
{
    (void)node;
    (void)initial_constraints;
    (void)paths;
    (void)agent;
    (void)lowerbound;
    (void)w;
    auto path = findWeightedPath();
    return {path, (int)path.size()};
}

Path WeightAStar::findPath(const ConstraintTable& constraint_table)
{
    (void)constraint_table;
    return findWeightedPath();
}

int WeightAStar::getTravelTime(int start, int end, const ConstraintTable& constraint_table, int upper_bound)
{
    (void)start;
    (void)end;
    (void)constraint_table;
    (void)upper_bound;
    auto path = findWeightedPath();
    return (int)path.size();
}

void WeightAStar::configureForMode(PlanMode mode, const vector<double>* heuristic)
{
    active_beam_width = 0;
    clearHeuristicOverride();
    if (mode == PlanMode::DefaultAStar)
        return;
    if (mode == PlanMode::HardGoalOwner)
    {
        if (default_beam_width > 0)
            active_beam_width = default_beam_width;
        return;
    }
    if (mode == PlanMode::HardGoalBlocker && heuristic != nullptr)
    {
        setHeuristicOverride(heuristic);
    }
}

void WeightAStar::cleanupAfterSearch()
{
    clearHeuristicOverride();
    active_beam_width = 0;
}
